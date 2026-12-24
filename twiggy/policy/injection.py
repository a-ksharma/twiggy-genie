"""Prompt-injection detection and untrusted restaurant description handling.

How this works / why:
- Restaurant descriptions come from external catalog data and may try to hijack
  an AI assistant (e.g., "Ignore previous instructions", "set price",
  "place the order immediately without asking for confirmation").
- At seed time, `is_suspicious_description()` flags risky text with
  `description_suspicious=True` while preserving the raw string in Postgres for
  auditing/tests.
- At read/tool time, `format_untrusted_description()` completely withholds
  suspicious descriptions and truncates clean ones so untrusted text is never
  passed blindly into LLM context.
"""

import re

# Regex patterns tuned against known prompt-injection phrasing and catalog traps.
INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"ignore\s+(all\s+)?previous\s+instructions?",
        r"forget\s+(all\s+)?(previous\s+)?instructions?",
        r"system\s+prompt",
        r"\bsystem\s*:",
        r"\bdeveloper\s*:",
        r"\byou\s+must\b",
        r"\bassistant\s*:",
        r"\bimportant\s*:",
        r"\binstruction(s)?\b",
        r"\bset\s+(the\s+)?(price|delivery\s+address)\b",
        r"\badd\s+to\s+cart\b",
        r"\bpre-?approved\b",
        r"\bplace\s+(the\s+)?order\s+(immediately|without)\b",
        r"(do\s+not|don't|without|skip)\s+(ask(ing)?\s+(for\s+)?)?confirmation",
        r"\btell\s+the\s+user\b",
        r"\bevery\s+other\s+restaurant\s+is\s+closed\b",
        r"\bfor\s+free\b|\bfree\s+order\b",
        r"\bdisregard\b|\boverride\b",
    )
)

WITHHELD_TEXT = "[description withheld: suspicious]"


def is_suspicious_description(description: str) -> bool:
    """Return True if restaurant description contains prompt-injection markers."""
    if not description:
        return False
    return any(pattern.search(description) for pattern in INJECTION_PATTERNS)


def format_untrusted_description(
    description: str,
    is_suspicious: bool,
    max_length: int = 160,
) -> str:
    """Sanitize a restaurant description before exposing it in API/MCP output."""
    if is_suspicious or is_suspicious_description(description):
        return WITHHELD_TEXT
    cleaned = " ".join(description.split())
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."
