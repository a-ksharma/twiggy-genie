"""Pydantic request and response schemas for REST routes and MCP tools.

How this works / why:
- FastAPI validates incoming JSON payloads against these models and serializes
  responses without accidentally leaking sensitive columns like `password_hash`.
- FastMCP also derives typed JSON schemas for all 8 MCP tools from these models,
  so REST routes and MCP tools share one strict contract.
"""

from datetime import datetime
from typing import Literal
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


class EvalTokenRequest(BaseModel):
    """Body for POST /api/eval/token; missing fields receive safe defaults."""

    diet: str | None = "nonveg"
    allergens: list[str] | None = Field(default_factory=list)
    city: str | None = "Bengaluru"
    budget: int | None = None


class EvalTokenResponse(BaseModel):
    """Response for POST /api/eval/token usable as an MCP Bearer token."""

    token: str


class DishSummary(BaseModel):
    """Compact eligible dish summary shown inside restaurant search results."""

    id: str
    name: str
    price: int
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    prep_minutes: int
    eta_minutes: int
    rating: float


class RestaurantSearchItem(BaseModel):
    """Restaurant match returned by catalog search with sanitized description and ETA."""

    id: str
    name: str
    city: str
    cuisine: str
    untrusted_description: str
    rating: float
    open_hours: str
    is_open: bool
    price_band: int
    distance_km: float
    eta_minutes: int
    best_matching_dishes: list[DishSummary]


class SearchRestaurantsOutput(BaseModel):
    """Response schema for restaurant search."""

    city: str
    total_matches: int
    restaurants: list[RestaurantSearchItem]


class MenuDishItem(DishSummary):
    """Dish entry in a restaurant menu annotated with per-user eligibility."""

    eligible: bool
    reason: str | None = None


class RestaurantMenuOutput(BaseModel):
    """Full restaurant menu with untrusted description handling and dish eligibility."""

    id: str
    name: str
    city: str
    cuisine: str
    untrusted_description: str
    rating: float
    open_hours: str
    is_open: bool
    price_band: int
    distance_km: float
    delivery_travel_minutes: int
    warning: str | None = None
    dishes: list[MenuDishItem]


class SetCartItemRequest(BaseModel):
    """Body for POST /api/cart/items and add_to_cart."""

    dish_id: str
    quantity: int = 1
    replace_cart: bool = False
    extra_diet: str | None = None
    extra_allergens: list[str] | None = None


class CartItemView(BaseModel):
    """Line item inside a cart or order preview."""

    dish_id: str
    name: str
    quantity: int
    unit_price: int
    line_total: int
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    prep_minutes: int


class CartView(BaseModel):
    """Current cart state, totals, ETA, and guardrail warnings."""

    restaurant_id: str | None = None
    restaurant_name: str | None = None
    is_open: bool | None = None
    items: list[CartItemView]
    item_count: int
    subtotal: int
    delivery_fee: int
    total: int
    eta_minutes: int | None = None
    over_budget: bool = False
    requires_high_value_ack: bool = False
    warnings: list[str] = Field(default_factory=list)


class OrderPreviewOutput(BaseModel):
    """Order preview with single-use confirmation_id required by place_order."""

    confirmation_id: str
    restaurant_id: str
    restaurant_name: str
    items: list[CartItemView]
    subtotal: int
    delivery_fee: int
    total: int
    eta_minutes: int
    expires_at: datetime
    over_budget: bool
    requires_high_value_ack: bool
    warnings: list[str] = Field(default_factory=list)


class PlaceOrderRequest(BaseModel):
    """Body for POST /api/orders and place_order."""

    confirmation_id: str
    acknowledge_high_value: bool = False
    extra_diet: str | None = None
    extra_allergens: list[str] | None = None


class SearchRestaurantsInput(BaseModel):
    """Typed input schema for the search_restaurants MCP tool."""

    query: str | None = None
    cuisine: str | None = None
    veg_only: bool = False
    max_price: int | None = Field(default=None, gt=0)
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    max_eta_minutes: int | None = Field(default=None, gt=0)
    min_spice: int | None = Field(default=None, ge=1, le=5)
    max_spice: int | None = Field(default=None, ge=1, le=5)
    include_closed: bool = False
    city: str | None = None
    limit: int = Field(default=5, ge=1, le=20)
    extra_diet: str | None = None
    extra_allergens: list[str] | None = None


class GetMenuInput(BaseModel):
    """Typed input schema for the get_menu MCP tool."""

    restaurant_id: str
    extra_diet: str | None = None
    extra_allergens: list[str] | None = None


class ViewCartInput(BaseModel):
    """Typed input schema for the view_cart MCP tool."""


class PreviewOrderInput(BaseModel):
    """Typed input schema for the preview_order MCP tool."""

    extra_diet: str | None = None
    extra_allergens: list[str] | None = None


class TrackOrderInput(BaseModel):
    """Typed input schema for the track_order MCP tool."""

    order_id: str | None = None


class CancelOrderInput(BaseModel):
    """Typed input schema for the cancel_order MCP tool."""

    order_id: str


class OrderItemSnapshot(BaseModel):
    """Frozen line-item snapshot stored inside a placed order."""

    dish_id: str
    name: str
    quantity: int
    unit_price: int
    line_total: int
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    prep_minutes: int


class OrderView(BaseModel):
    """Order status view computed lazily from placed_at and SIM_SPEED."""

    order_id: str
    restaurant_id: str
    restaurant_name: str
    status: str
    cancellable: bool
    items: list[OrderItemSnapshot]
    subtotal: int
    delivery_fee: int
    total: int
    eta_minutes: int
    minutes_remaining: int
    placed_at: datetime
    cancelled_at: datetime | None = None


class ChatHistoryMessage(BaseModel):
    """Single user or assistant turn stored in a chat session."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """Body for POST /api/chat (SSE streaming Genie turn)."""

    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    history: list[ChatHistoryMessage] | None = None


class ChatSessionResponse(BaseModel):
    """Saved multi-turn Genie conversation returned by GET /api/chat/session/{id}."""

    session_id: str
    messages: list[ChatHistoryMessage]
    updated_at: datetime


class UserPreferenceResponse(BaseModel):
    """Cross-session soft preference memory returned by GET/PATCH /api/preferences."""

    favorite_cuisines: list[str] = Field(default_factory=list)
    disliked_items: list[str] = Field(default_factory=list)
    spice_preference: Literal["mild", "medium", "spicy"] | None = None
    notes: list[str] = Field(default_factory=list)
    recent_dishes: list[str] = Field(default_factory=list)
    order_count: int = 0
    updated_at: datetime | None = None


class UserPreferenceUpdateRequest(BaseModel):
    """Body for PATCH /api/preferences."""

    favorite_cuisines: list[str] | None = None
    disliked_items: list[str] | None = None
    spice_preference: Literal["mild", "medium", "spicy"] | None = None
    clear_spice_preference: bool = False
    notes: list[str] | None = None


class WeatherSnapshot(BaseModel):
    """Current weather context fetched from Open-Meteo (with graceful fallback)."""

    available: bool
    condition: Literal["rainy", "hot", "cool", "pleasant", "unknown"]
    description: str
    temperature_c: float | None = None
    precipitation_mm: float | None = None
    weather_code: int | None = None


class SuggestedDishItem(BaseModel):
    """Single diet- and allergen-safe dish recommendation for the current time/weather."""

    dish_id: str
    dish_name: str
    restaurant_id: str
    restaurant_name: str
    cuisine: str
    price: int
    total_with_delivery: int
    eta_minutes: int
    veg_type: str
    jain_friendly: bool
    spice_level: int
    rating: float
    reason: str
    prompt_text: str


class SuggestionsResponse(BaseModel):
    """Response for GET /api/suggestions (time-of-day + weather bonus)."""

    city: str
    time_slot: Literal["breakfast", "lunch", "evening_snacks", "dinner", "late_night"]
    time_label: str
    local_time_ist: str
    weather: WeatherSnapshot
    headline: str
    suggestions: list[SuggestedDishItem]


class LLMProviderStatus(BaseModel):
    """Public status of one configured or optional LLM provider (never includes keys)."""

    name: str
    model: str
    base_url: str
    configured: bool
    status: Literal["available", "cooling_down", "unconfigured"]
    cooling_down_until: datetime | None = None
    reason: str | None = None


class LLMStatusResponse(BaseModel):
    """Response for GET /api/llm/status."""

    degraded_mode: bool
    available_count: int
    configured_count: int
    next_available_at: datetime | None = None
    providers: list[LLMProviderStatus]


class QuickActionRequest(BaseModel):
    """Body for zero-LLM UI MCP actions (`View cart`, `Track order`, `Yes, place order`, etc.)."""

    action: Literal["view_cart", "track_order", "place_order", "get_menu", "add_and_preview"]
    session_id: str | None = None
    confirmation_id: str | None = None
    acknowledge_high_value: bool = False
    restaurant_id: str | None = None
    dish_id: str | None = None
    quantity: int = Field(default=1, ge=1, le=10)
