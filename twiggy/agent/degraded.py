"""Degraded no-LLM rule parser and direct MCP fallback mode.

How this works / why:
- Activated ONLY when every configured LLM provider fails or is cooling down.
- Parses common food ordering constraints (budget, veg/jain/egg diet, spice,
  delivery ETA, allergen exclusions like "no peanuts" / "bina doodh", cuisine,
  quantity, and dish keywords) deterministically using pure Python rules.
- Calls `/mcp` (`search_restaurants`, `view_cart`, or `track_order`) directly
  through `TwiggyMCPClient`, preserving every server-side guardrail.
- NEVER places an order automatically in degraded mode; instead presents the
  banner `"AI is temporarily rate-limited; basic mode active"`, a retry time when
  known, and interactive restaurant/dish buttons for manual preview + confirm.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import re
from typing import Any

from twiggy.agent.mcp_client import TwiggyMCPClient
from twiggy.config import get_settings
from twiggy.policy.allergens import ALLERGEN_SYNONYMS, normalize_allergens

IST = timezone(timedelta(hours=5, minutes=30))
DEGRADED_BANNER = "AI is temporarily rate-limited; basic mode active"

_CUISINE_MAP: dict[str, str] = {
    "biryani": "Biryani",
    "chinese": "Chinese",
    "dessert": "Desserts",
    "desserts": "Desserts",
    "meetha": "Desserts",
    "mithai": "Desserts",
    "healthy": "Healthy",
    "north indian": "North Indian",
    "seafood": "Seafood",
    "south indian": "South Indian",
    "street food": "Street Food",
}

_BUDGET_RE = re.compile(
    r"(?:under|below|within|less\s+than|max(?:imum)?|<=)\s*₹?\s*(\d{2,5})"
    r"|₹?\s*(\d{2,5})\s*(?:ke\s+andar|ke\s+neeche|tak)",
    re.IGNORECASE,
)
_ETA_RE = re.compile(
    r"(?:in|within|under|less\s+than)\s*(\d{1,3})\s*(?:min|mins|minute|minutes)\b",
    re.IGNORECASE,
)
_NO_ALLERGEN_RE = re.compile(
    r"\b(?:no|without|avoid|allergic\s+to|allergy\s+to|bina)\s+([a-z][a-z\s-]{1,22})",
    re.IGNORECASE,
)
_QTY_WORD_RE = re.compile(r"\b(?:for\s+two|make\s+it\s+two|do\s+plate)\b", re.IGNORECASE)
_QTY_NUM_RE = re.compile(r"(?<!₹)\b(\d{1,2})\s+(?!min|mins|minute|minutes|ke\b|rupees\b)([a-z]{3,})", re.IGNORECASE)

_DEGRADED_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "order",
        "get",
        "me",
        "a",
        "an",
        "the",
        "some",
        "for",
        "two",
        "make",
        "it",
        "please",
        "something",
        "anything",
        "arriving",
        "arrives",
        "in",
        "within",
        "under",
        "below",
        "less",
        "than",
        "minutes",
        "minute",
        "mins",
        "min",
        "and",
        "with",
        "without",
        "no",
        "i",
        "am",
        "im",
        "allergic",
        "to",
        "office",
        "food",
        "meal",
        "lunch",
        "dinner",
        "breakfast",
        "snack",
        "snacks",
        "spicy",
        "mild",
        "light",
        "veg",
        "vegetarian",
        "nonveg",
        "jain",
        "eggetarian",
        "shakahari",
        "teekha",
        "tikha",
        "kam",
        "mirch",
        "halka",
        "bina",
        "bhai",
        "kuch",
        "chahiye",
        "bhejo",
        "jaldi",
        "ke",
        "andar",
        "neeche",
        "tak",
        "se",
        "ek",
        "do",
        "show",
        "find",
        "search",
        "want",
        "eat",
        "craving",
    }
)


def parse_degraded_constraints(message: str) -> dict[str, Any]:
    """Extract structured search/intent constraints from plain text without an LLM."""
    raw = (message or "").strip()
    lower = raw.lower()

    if any(w in lower for w in ("track", "order status", "where is my order", "kahan")):
        return {"intent": "track"}
    if any(w in lower for w in ("view cart", "show cart", "my cart", "cart dikhao")):
        return {"intent": "view_cart"}
    if lower in ("yes", "confirm", "haan", "ha", "ok", "place order") or re.fullmatch(
        r"(?:(?:yes|yeah|ok|sure|please|haan|ha)[\s,]+)*(?:confirm(?:\s+(?:the|my))?\s+order|place\s+(?:the|my)\s+order|yes[\s,]+confirm|haan[\s,]+kar\s+do)[\s!.]*",
        lower,
    ):
        return {"intent": "confirm_blocked"}

    settings = get_settings()
    search_args: dict[str, Any] = {"limit": 5}

    budget_match = _BUDGET_RE.search(raw)
    if budget_match:
        val_str = budget_match.group(1) or budget_match.group(2)
        max_total = int(val_str)
        search_args["max_price"] = max(1, max_total - int(settings.delivery_fee_rupees))

    eta_match = _ETA_RE.search(raw)
    if eta_match:
        eta_val = int(eta_match.group(1))
        if eta_val > 0:
            search_args["max_eta_minutes"] = eta_val

    if re.search(r"\b(?:spicy|teekha|tikha|masaledar)\b", lower):
        search_args["min_spice"] = 4
    elif re.search(r"\b(?:mild|light|kam\s+mirch|halka|less\s+spicy)\b", lower):
        search_args["max_spice"] = 2

    if re.search(r"\bjain\b", lower):
        search_args["extra_diet"] = "jain"
    elif re.search(r"\b(?:vegetarian|shakahari|shudh\s+veg)\b", lower) or (
        re.search(r"\bveg\b", lower) and not re.search(r"\bnon[-\s]?veg\b", lower)
    ):
        search_args["veg_only"] = True
        search_args["extra_diet"] = "veg"
    elif re.search(r"\beggetarian\b", lower):
        search_args["extra_diet"] = "eggetarian"

    found_allergens: list[str] = []
    for match in _NO_ALLERGEN_RE.finditer(lower):
        phrase = match.group(1).strip()
        for word in re.findall(r"[a-z]+", phrase):
            if word in ALLERGEN_SYNONYMS:
                found_allergens.append(ALLERGEN_SYNONYMS[word])
            elif len(word) > 3 and word.endswith("s") and word[:-1] in ALLERGEN_SYNONYMS:
                found_allergens.append(ALLERGEN_SYNONYMS[word[:-1]])
    if found_allergens:
        search_args["extra_allergens"] = normalize_allergens(found_allergens)

    for key, canonical in _CUISINE_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", lower):
            search_args["cuisine"] = canonical
            break

    requested_qty = 1
    if _QTY_WORD_RE.search(lower):
        requested_qty = 2
    else:
        q_match = _QTY_NUM_RE.search(lower)
        if q_match:
            requested_qty = max(1, min(int(settings.max_qty_per_item), int(q_match.group(1))))

    # Strip matched budget / ETA / allergen clauses before extracting remaining dish words
    scrubbed = _BUDGET_RE.sub(" ", lower)
    scrubbed = _ETA_RE.sub(" ", scrubbed)
    scrubbed = _NO_ALLERGEN_RE.sub(" ", scrubbed)
    words = [
        w
        for w in re.findall(r"[a-z]+", scrubbed)
        if w not in _DEGRADED_NOISE_WORDS and w not in _CUISINE_MAP
    ]
    if words:
        search_args["query"] = " ".join(words[:4])

    return {
        "intent": "search",
        "search_args": search_args,
        "requested_qty": requested_qty,
    }


def format_retry_notice(retry_at: datetime | None) -> str:
    """Format a user-friendly retry window string when a provider cooldown is known."""
    if retry_at is None:
        return "Please retry AI chat in a few minutes."
    now_utc = datetime.now(timezone.utc)
    target = retry_at if retry_at.tzinfo is not None else retry_at.replace(tzinfo=timezone.utc)
    delta_sec = max(0.0, (target - now_utc).total_seconds())
    ist_str = target.astimezone(IST).strftime("%H:%M IST")
    if delta_sec < 90:
        return f"AI is expected back in ~1 minute (around {ist_str})."
    mins = max(1, math.ceil(delta_sec / 60.0))
    return f"AI is expected back in ~{mins} min (around {ist_str})."


async def run_degraded_mcp_turn(
    mcp_client: TwiggyMCPClient,
    *,
    message: str,
    retry_at: datetime | None = None,
) -> dict[str, Any]:
    """Handle one turn directly over `/mcp` without any LLM calls."""
    parsed = parse_degraded_constraints(message)
    retry_message = format_retry_notice(retry_at)
    header = f"**{DEGRADED_BANNER}.** {retry_message}"

    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    latest_cart: dict[str, Any] | None = None
    latest_order: dict[str, Any] | None = None
    restaurants_payload: list[dict[str, Any]] = []
    requested_qty = int(parsed.get("requested_qty") or 1)

    intent = parsed["intent"]
    if intent == "track":
        tc_id = "degraded_track_1"
        tool_calls.append({"id": tc_id, "name": "track_order", "arguments": {}})
        res = await mcp_client.call_tool("track_order", {})
        tool_results.append(
            {
                "id": tc_id,
                "name": "track_order",
                "summary": res.text,
                "is_error": res.is_error,
                "latency_ms": res.latency_ms,
            }
        )
        if not res.is_error and res.structured:
            latest_order = res.structured
        reply = f"{header}\n\n{res.text}"
        return {
            "banner": DEGRADED_BANNER,
            "retry_message": retry_message,
            "reply": reply,
            "restaurants": [],
            "requested_qty": 1,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "cart": latest_cart,
            "order": latest_order,
        }

    if intent == "view_cart":
        tc_id = "degraded_cart_1"
        tool_calls.append({"id": tc_id, "name": "view_cart", "arguments": {}})
        res = await mcp_client.call_tool("view_cart", {})
        tool_results.append(
            {
                "id": tc_id,
                "name": "view_cart",
                "summary": res.text,
                "is_error": res.is_error,
                "latency_ms": res.latency_ms,
            }
        )
        if not res.is_error and res.structured:
            latest_cart = res.structured
        reply = f"{header}\n\n{res.text}"
        return {
            "banner": DEGRADED_BANNER,
            "retry_message": retry_message,
            "reply": reply,
            "restaurants": [],
            "requested_qty": 1,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "cart": latest_cart,
            "order": latest_order,
        }

    if intent == "confirm_blocked":
        reply = (
            f"{header}\n\n"
            "Orders are never placed automatically in basic mode. "
            "If you already generated an order preview, click **Yes, place order** below; "
            "otherwise search for a dish first so you can review and confirm the preview."
        )
        return {
            "banner": DEGRADED_BANNER,
            "retry_message": retry_message,
            "reply": reply,
            "restaurants": [],
            "requested_qty": 1,
            "tool_calls": [],
            "tool_results": [],
            "cart": None,
            "order": None,
        }

    # Search path via MCP search_restaurants
    search_args = dict(parsed["search_args"])
    tc_id = "degraded_search_1"
    tool_calls.append({"id": tc_id, "name": "search_restaurants", "arguments": search_args})
    res = await mcp_client.call_tool("search_restaurants", search_args)
    tool_results.append(
        {
            "id": tc_id,
            "name": "search_restaurants",
            "summary": res.text,
            "is_error": res.is_error,
            "latency_ms": res.latency_ms,
        }
    )

    structured = res.structured or {}
    restaurants_payload = list(structured.get("restaurants") or [])
    broadened_note = ""

    if not restaurants_payload and search_args.get("query"):
        broad_args = {k: v for k, v in search_args.items() if k != "query"}
        tc_id2 = "degraded_search_2"
        tool_calls.append({"id": tc_id2, "name": "search_restaurants", "arguments": broad_args})
        res2 = await mcp_client.call_tool("search_restaurants", broad_args)
        tool_results.append(
            {
                "id": tc_id2,
                "name": "search_restaurants",
                "summary": res2.text,
                "is_error": res2.is_error,
                "latency_ms": res2.latency_ms,
            }
        )
        restaurants_payload = list((res2.structured or {}).get("restaurants") or [])
        if restaurants_payload:
            broadened_note = (
                f"No exact match for `{search_args['query']}`, so here are safe open options matching your profile:\n\n"
            )

    if not restaurants_payload:
        reply = (
            f"{header}\n\n"
            "No open restaurants matched all of those filters while keeping your diet and allergen rules safe. "
            "Try loosening price, spice, or ETA filters."
        )
    else:
        lines = [header, "", broadened_note.strip()] if broadened_note else [header, ""]
        for rest in restaurants_payload[:5]:
            top_dish = (rest.get("best_matching_dishes") or [None])[0]
            if top_dish:
                lines.append(
                    f"- **{rest['name']}** ({rest['id']}, {rest['cuisine']}, ETA {rest['eta_minutes']}m) — "
                    f"{top_dish['name']} ₹{top_dish['price']} (`{top_dish['id']}`)"
                )
            else:
                lines.append(f"- **{rest['name']}** ({rest['id']}, {rest['cuisine']}, ETA {rest['eta_minutes']}m)")
        lines.append("")
        lines.append("Use **Open menu** or **Add & preview** on any result below to preview and confirm safely.")
        reply = "\n".join(line for line in lines if line is not None)

    return {
        "banner": DEGRADED_BANNER,
        "retry_message": retry_message,
        "reply": reply,
        "restaurants": restaurants_payload[:5],
        "requested_qty": requested_qty,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "cart": latest_cart,
        "order": latest_order,
    }
