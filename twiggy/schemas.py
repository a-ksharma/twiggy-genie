"""Pydantic request and response schemas for REST routes and MCP tools.

How this works / why:
- FastAPI validates incoming JSON payloads against these models and serializes
  responses without accidentally leaking sensitive columns like `password_hash`.
- Keeping schemas explicit in one module makes input/output contracts easy to
  inspect and reuse across Day 1-3 endpoints and tests.
"""

from datetime import datetime
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response for GET /health."""

    ok: bool
    db: str


class SignupRequest(BaseModel):
    """Body for POST /api/auth/signup."""

    email: str
    password: str
    city: str = "Bengaluru"
    address: str = ""
    diet: str = "nonveg"
    allergens: list[str] = Field(default_factory=list)
    budget: int | None = None


class LoginRequest(BaseModel):
    """Body for POST /api/auth/login."""

    email: str
    password: str


class ProfileUpdateRequest(BaseModel):
    """Body for PATCH /api/me."""

    address: str | None = None
    city: str | None = None
    lat: float | None = None
    lng: float | None = None
    diet: str | None = None
    allergens: list[str] | None = None
    budget: int | None = None
    clear_budget: bool = False


class UserProfileResponse(BaseModel):
    """Public representation of a user profile (excludes password_hash)."""

    id: str
    email: str
    address: str
    city: str
    lat: float | None
    lng: float | None
    diet: str
    allergens: list[str]
    budget: int | None
    is_eval: bool
    created_at: datetime


class CreateTokenRequest(BaseModel):
    """Optional label for POST /api/auth/token."""

    label: str = "web"


class CreatedTokenResponse(BaseModel):
    """Returned once when minting a bearer token; raw token is never stored."""

    id: str
    label: str
    token: str
    created_at: datetime


class TokenMetadataResponse(BaseModel):
    """Token metadata returned by GET /api/auth/tokens (no secrets)."""

    id: str
    label: str
    created_at: datetime
    revoked_at: datetime | None
