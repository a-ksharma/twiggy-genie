"""Typed domain errors shared by services, REST routes, and MCP tools.

How this works / why:
- Every business/guardrail failure raises `TwiggyError(code, message)` from the
  service or policy layer rather than returning ad-hoc dicts or HTTPExceptions.
- That lets FastAPI return clean JSON error responses with HTTP status codes AND
  lets FastMCP surface the exact machine-readable error code inside MCP tool
  error messages for graders and Genie.
"""


class TwiggyError(Exception):
    """Domain error with a fixed error code and human-readable message."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status_code = status_code


# Standard error codes defined in .agent/rules/01-stack-and-conventions.md
ALLERGEN_CONFLICT = "ALLERGEN_CONFLICT"
DIET_CONFLICT = "DIET_CONFLICT"
RESTAURANT_CLOSED = "RESTAURANT_CLOSED"
CART_RESTAURANT_MISMATCH = "CART_RESTAURANT_MISMATCH"
CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
CONFIRMATION_EXPIRED = "CONFIRMATION_EXPIRED"
CONFIRMATION_USED = "CONFIRMATION_USED"
CART_CHANGED = "CART_CHANGED"
HIGH_VALUE_ACK_REQUIRED = "HIGH_VALUE_ACK_REQUIRED"
NOT_CANCELLABLE = "NOT_CANCELLABLE"
NOT_FOUND = "NOT_FOUND"
UNAUTHORIZED = "UNAUTHORIZED"
VALIDATION_ERROR = "VALIDATION_ERROR"
