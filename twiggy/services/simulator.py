"""Lazy serverless order lifecycle simulator.

How this works / why:
- Serverless Vercel functions cannot run background timers or sleep loops, so
  order progression is computed purely on read as a function of
  `(now - order.placed_at) * SIM_SPEED`.
- Transitions: PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED
  (or CANCELLED if `cancelled_at` is set).
- Cancellation is permitted ONLY before `PREPARING` (i.e. `PLACED` or `ACCEPTED`).
"""

from dataclasses import dataclass
from datetime import datetime
import math

from twiggy.config import get_settings
from twiggy.models import Order, utcnow
from twiggy.policy.confirmation import normalize_utc


@dataclass(frozen=True)
class OrderProgress:
    """Simulated order state and remaining ETA computed from elapsed time."""

    status: str
    cancellable: bool
    minutes_remaining: int


def compute_order_progress(
    order: Order,
    *,
    now: datetime | None = None,
    sim_speed: float | None = None,
) -> OrderProgress:
    """Compute simulated order status and minutes remaining on read."""
    if order.cancelled_at is not None:
        return OrderProgress(status="CANCELLED", cancellable=False, minutes_remaining=0)

    speed = float(sim_speed if sim_speed is not None else get_settings().sim_speed)
    effective_speed = max(0.01, speed)

    current_time = normalize_utc(now) if now is not None else utcnow()
    placed_at = normalize_utc(order.placed_at)
    elapsed_sec = max(0.0, (current_time - placed_at).total_seconds()) * effective_speed

    eta_sec = max(60.0, float(order.eta_minutes) * 60.0)
    placed_end = min(30.0, eta_sec * 0.10)
    accepted_end = min(120.0, eta_sec * 0.25)
    preparing_end = max(accepted_end + 1.0, eta_sec * 0.60)

    if elapsed_sec < placed_end:
        status = "PLACED"
    elif elapsed_sec < accepted_end:
        status = "ACCEPTED"
    elif elapsed_sec < preparing_end:
        status = "PREPARING"
    elif elapsed_sec < eta_sec:
        status = "OUT_FOR_DELIVERY"
    else:
        status = "DELIVERED"

    cancellable = status in ("PLACED", "ACCEPTED")
    minutes_remaining = (
        0
        if status == "DELIVERED"
        else max(1, math.ceil((eta_sec - elapsed_sec) / 60.0))
    )
    return OrderProgress(
        status=status,
        cancellable=cancellable,
        minutes_remaining=minutes_remaining,
    )
