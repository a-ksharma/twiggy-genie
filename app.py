"""FastAPI entrypoint for Twiggy Genie (REST API + static UI + mounted /mcp).

How this works / why:
- Single ASGI app (`app`) deployed on Vercel and run locally via `uvicorn app:app`.
- Exposes `/health` (with live DB ping), auth & profile routes (`/api/auth/*`,
  `/api/me`), `/api/eval/token` (rate-limited eval user minting), commerce routes
  (`/api/restaurants*`, `/api/cart*`, `/api/orders*`), and `public/index.html` at `/`.
- Mounts FastMCP's stateless Streamable HTTP app at `/mcp` with `mcp_app.lifespan`
  so external MCP clients and Genie hit the exact same endpoint.
- Converts `TwiggyError` domain exceptions into structured JSON responses.
"""

import asyncio
from collections import defaultdict, deque
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import httpx2
from sqlalchemy.orm import Session

from twiggy.agent.llm import get_active_cooldowns, resolve_llm_providers
from twiggy.agent.loop import run_genie_turn
from twiggy.agent.mcp_client import TwiggyMCPClient
from twiggy.config import get_settings
import twiggy.db as db_mod
from twiggy.errors import UNAUTHORIZED, VALIDATION_ERROR, TwiggyError
from twiggy.mcp_server import create_mcp_http_app
from twiggy.models import Confirmation, User
from twiggy.policy.confirmation import (
    compute_cart_hash,
    get_usable_confirmation,
    normalize_utc,
)
from twiggy.schemas import (
    CartView,
    ChatHistoryMessage,
    ChatRequest,
    ChatSessionResponse,
    CreatedTokenResponse,
    CreateTokenRequest,
    EvalTokenRequest,
    EvalTokenResponse,
    HealthResponse,
    LLMProviderStatus,
    LLMStatusResponse,
    LoginRequest,
    OrderPreviewOutput,
    OrderView,
    PlaceOrderRequest,
    ProfileUpdateRequest,
    QuickActionRequest,
    RestaurantMenuOutput,
    SearchRestaurantsOutput,
    SetCartItemRequest,
    SignupRequest,
    SuggestionsResponse,
    TokenMetadataResponse,
    UserPreferenceResponse,
    UserPreferenceUpdateRequest,
    UserProfileResponse,
)
from twiggy.services.auth import (
    SESSION_COOKIE_NAME,
    authenticate_bearer_token,
    create_eval_user_with_token,
    get_user_by_id,
    issue_api_token,
    list_api_tokens,
    login_user,
    revoke_api_token,
    sign_session_token,
    signup_user,
    update_user_profile,
    verify_session_token,
)
from twiggy.services.cart import clear_cart, load_user_cart, set_cart_item, view_cart
from twiggy.services.catalog import get_menu, search_restaurants
from twiggy.services.chat import (
    append_chat_turn,
    get_chat_session,
    get_or_create_chat_session,
)
from twiggy.services.orders import (
    cancel_order,
    list_orders,
    place_order,
    preview_order,
    track_order,
)
from twiggy.services.preferences import (
    clear_user_preferences,
    format_preference_memory,
    get_user_preferences,
    learn_preferences_from_message,
    update_user_preferences,
)
from twiggy.services.suggestions import format_context_hint, get_contextual_suggestions

PUBLIC_INDEX = Path(__file__).resolve().parent / "public" / "index.html"
MCP_SESSION_COOKIE_NAME = "twiggy_mcp_token"
_EVAL_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)

mcp_app = create_mcp_http_app()
app = FastAPI(
    title="Twiggy Genie",
    version="0.1.0",
    lifespan=mcp_app.lifespan,
)


@app.exception_handler(TwiggyError)
async def handle_twiggy_error(_request: Request, exc: TwiggyError) -> JSONResponse:
    """Return consistent JSON error payloads for domain and validation errors."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
    )


def _set_session_cookie(request: Request, response: Response, user_id: str) -> None:
    """Attach signed HTTP-only session cookie (Secure when served over HTTPS)."""
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    is_https = proto == "https"
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=sign_session_token(user_id),
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=60 * 60 * 24 * 7,
        path="/",
    )


def _enforce_eval_rate_limit(request: Request) -> None:
    """Apply a per-IP sliding-window limit to /api/eval/token."""
    limit = get_settings().eval_token_rate_limit_per_min
    if limit <= 0:
        return
    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "unknown")
    )
    now = time.monotonic()
    bucket = _EVAL_RATE_BUCKETS[client_ip]
    cutoff = now - 60.0
    while bucket and bucket[0] < cutoff:
        bucket.popleft()
    if len(bucket) >= limit:
        raise TwiggyError(
            "RATE_LIMITED",
            "Too many eval token requests. Please retry in a minute.",
            status_code=429,
        )
    bucket.append(now)


def _to_profile(user: User) -> UserProfileResponse:
    """Serialize a User ORM row without leaking password_hash."""
    return UserProfileResponse(
        id=user.id,
        email=user.email,
        address=user.address,
        city=user.city,
        lat=user.lat,
        lng=user.lng,
        diet=user.diet,
        allergens=list(user.allergens or []),
        budget=user.budget,
        is_eval=user.is_eval,
        created_at=user.created_at,
    )


def get_current_user(
    request: Request,
    db: Session = Depends(db_mod.get_db),
) -> User:
    """Authenticate caller from Bearer token or signed session cookie."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        raw_token = auth_header[7:].strip()
        user = authenticate_bearer_token(db, raw_token)
        if user is not None:
            return user
        raise TwiggyError(UNAUTHORIZED, "Invalid or revoked bearer token.", 401)

    session_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    user_id = verify_session_token(session_cookie)
    if user_id is not None:
        user = get_user_by_id(db, user_id)
        if user is not None:
            return user

    raise TwiggyError(UNAUTHORIZED, "Authentication required.", 401)


@app.get("/", include_in_schema=False)
def serve_home() -> Response:
    """Serve the static vanilla-JS web UI."""
    if PUBLIC_INDEX.exists():
        return FileResponse(PUBLIC_INDEX)
    return JSONResponse({"name": "Twiggy Genie", "health": "/health", "mcp": "/mcp"})


@app.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(db_mod.get_db)) -> Response:
    """Verify API health and live database connectivity."""
    try:
        db_mod.ping_db(db)
        return JSONResponse(status_code=200, content={"ok": True, "db": "ok"})
    except Exception:
        return JSONResponse(status_code=503, content={"ok": False, "db": "error"})


@app.post("/api/eval/token", response_model=EvalTokenResponse)
def create_eval_token(
    payload: EvalTokenRequest,
    request: Request,
    db: Session = Depends(db_mod.get_db),
) -> EvalTokenResponse:
    """Provision a fresh ephemeral eval user and return its MCP bearer token."""
    if not get_settings().eval_token_enabled:
        raise TwiggyError(UNAUTHORIZED, "Eval token endpoint is disabled.", 403)
    _enforce_eval_rate_limit(request)
    raw_token = create_eval_user_with_token(
        db,
        diet=payload.diet,
        allergens=payload.allergens,
        city=payload.city,
        budget=payload.budget,
    )
    db.commit()
    return EvalTokenResponse(token=raw_token)


@app.post("/api/auth/signup", response_model=UserProfileResponse, status_code=201)
def auth_signup(
    payload: SignupRequest,
    request: Request,
    response: Response,
    db: Session = Depends(db_mod.get_db),
) -> UserProfileResponse:
    """Register a user account, set session cookie, and return profile."""
    user = signup_user(
        db,
        email=payload.email,
        password=payload.password,
        city=payload.city,
        address=payload.address,
        diet=payload.diet,
        allergens=payload.allergens,
        budget=payload.budget,
    )
    db.commit()
    db.refresh(user)
    _set_session_cookie(request, response, user.id)
    return _to_profile(user)


@app.post("/api/auth/login", response_model=UserProfileResponse)
def auth_login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(db_mod.get_db),
) -> UserProfileResponse:
    """Verify credentials, set session cookie, and return profile."""
    user = login_user(db, email=payload.email, password=payload.password)
    _set_session_cookie(request, response, user.id)
    return _to_profile(user)


@app.post("/api/auth/logout")
def auth_logout(response: Response) -> dict[str, bool]:
    """Clear browser session and web Genie MCP cookies."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(key=MCP_SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@app.post("/api/auth/token", response_model=CreatedTokenResponse, status_code=201)
def create_mcp_token(
    payload: CreateTokenRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> CreatedTokenResponse:
    """Mint a revocable per-user MCP bearer token (plaintext returned once)."""
    raw_token, row = issue_api_token(db, user.id, label=payload.label)
    db.commit()
    db.refresh(row)
    return CreatedTokenResponse(
        id=row.id,
        label=row.label,
        token=raw_token,
        created_at=row.created_at,
    )


@app.get("/api/auth/tokens", response_model=list[TokenMetadataResponse])
def get_mcp_tokens(
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> list[TokenMetadataResponse]:
    """List token metadata owned by the authenticated user."""
    rows = list_api_tokens(db, user.id)
    return [
        TokenMetadataResponse(
            id=row.id,
            label=row.label,
            created_at=row.created_at,
            revoked_at=row.revoked_at,
        )
        for row in rows
    ]


@app.delete("/api/auth/token/{token_id}")
def delete_mcp_token(
    token_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> dict[str, bool]:
    """Revoke one of the authenticated user's MCP bearer tokens."""
    revoke_api_token(db, user.id, token_id)
    db.commit()
    return {"ok": True}


@app.get("/api/me", response_model=UserProfileResponse)
def get_me(user: User = Depends(get_current_user)) -> UserProfileResponse:
    """Return the authenticated user's profile."""
    return _to_profile(user)


@app.patch("/api/me", response_model=UserProfileResponse)
def patch_me(
    payload: ProfileUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> UserProfileResponse:
    """Update the authenticated user's address, city, diet, allergens, or budget."""
    updated = update_user_profile(
        db,
        user,
        address=payload.address,
        city=payload.city,
        lat=payload.lat,
        lng=payload.lng,
        diet=payload.diet,
        allergens=payload.allergens,
        budget=payload.budget,
        clear_budget=payload.clear_budget,
    )
    db.commit()
    db.refresh(updated)
    return _to_profile(updated)


@app.get("/api/preferences", response_model=UserPreferenceResponse)
def get_preferences(
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> UserPreferenceResponse:
    """Return persistent cross-session preference memory for the caller (G2)."""
    return get_user_preferences(db, user.id)


@app.patch("/api/preferences", response_model=UserPreferenceResponse)
def patch_preferences(
    payload: UserPreferenceUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> UserPreferenceResponse:
    """Update persistent cross-session preference memory for the caller (G2)."""
    updated = update_user_preferences(
        db,
        user.id,
        favorite_cuisines=payload.favorite_cuisines,
        disliked_items=payload.disliked_items,
        spice_preference=payload.spice_preference,
        clear_spice_preference=payload.clear_spice_preference,
        notes=payload.notes,
    )
    db.commit()
    return updated


@app.delete("/api/preferences", response_model=UserPreferenceResponse)
def delete_preferences(
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> UserPreferenceResponse:
    """Clear learned preference memory for the authenticated user (G2)."""
    cleared = clear_user_preferences(db, user.id)
    db.commit()
    return cleared


@app.get("/api/suggestions", response_model=SuggestionsResponse)
def rest_get_suggestions(
    limit: int = Query(default=4, ge=1, le=8),
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> SuggestionsResponse:
    """Return diet/allergen-safe picks tailored to IST time of day and weather (Bonus)."""
    return get_contextual_suggestions(db, user, limit=limit)


@app.get("/api/restaurants", response_model=SearchRestaurantsOutput)
def rest_search_restaurants(
    query: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta_minutes: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    include_closed: bool = False,
    city: str | None = None,
    limit: int = Query(default=5, ge=1, le=20),
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> SearchRestaurantsOutput:
    """Search restaurants and eligible dishes for the authenticated user."""
    return search_restaurants(
        db,
        user,
        query=query,
        cuisine=cuisine,
        veg_only=veg_only,
        max_price=max_price,
        min_rating=min_rating,
        max_eta_minutes=max_eta_minutes,
        min_spice=min_spice,
        max_spice=max_spice,
        include_closed=include_closed,
        city=city,
        limit=limit,
    )


@app.get("/api/restaurants/{restaurant_id}/menu", response_model=RestaurantMenuOutput)
def rest_get_menu(
    restaurant_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> RestaurantMenuOutput:
    """Return a restaurant's menu annotated with per-user dish eligibility."""
    return get_menu(db, user, restaurant_id)


@app.get("/api/cart", response_model=CartView)
def rest_view_cart(
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> CartView:
    """Return the authenticated user's cart, totals, ETA, and warnings."""
    return view_cart(db, user)


@app.post("/api/cart/items", response_model=CartView)
def rest_set_cart_item(
    payload: SetCartItemRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> CartView:
    """Set item quantity in cart (0 removes; replace_cart switches restaurant)."""
    cart_view = set_cart_item(
        db,
        user,
        dish_id=payload.dish_id,
        quantity=payload.quantity,
        replace_cart=payload.replace_cart,
        extra_diet=payload.extra_diet,
        extra_allergens=payload.extra_allergens,
    )
    db.commit()
    return cart_view


@app.delete("/api/cart", response_model=CartView)
def rest_clear_cart(
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> CartView:
    """Empty the authenticated user's cart."""
    cart_view = clear_cart(db, user)
    db.commit()
    return cart_view


@app.post("/api/orders/preview", response_model=OrderPreviewOutput)
def rest_preview_order(
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> OrderPreviewOutput:
    """Validate cart and issue a single-use confirmation_id for checkout."""
    preview = preview_order(db, user)
    db.commit()
    return preview


@app.post("/api/orders", response_model=OrderView, status_code=201)
def rest_place_order(
    payload: PlaceOrderRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> OrderView:
    """Place an order using a valid confirmation_id from preview_order."""
    order = place_order(
        db,
        user,
        confirmation_id=payload.confirmation_id,
        acknowledge_high_value=payload.acknowledge_high_value,
        extra_diet=payload.extra_diet,
        extra_allergens=payload.extra_allergens,
    )
    db.commit()
    return order


@app.get("/api/orders", response_model=list[OrderView])
def rest_list_orders(
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> list[OrderView]:
    """List orders belonging to the authenticated user."""
    return list_orders(db, user)


@app.get("/api/orders/{order_id}", response_model=OrderView)
def rest_track_order(
    order_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> OrderView:
    """Track an order's simulated lifecycle status and remaining ETA."""
    return track_order(db, user, order_id)


@app.post("/api/orders/{order_id}/cancel", response_model=OrderView)
def rest_cancel_order(
    order_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> OrderView:
    """Cancel an order before it enters PREPARING."""
    order = cancel_order(db, user, order_id)
    db.commit()
    return order


def _resolve_authenticated_user_id(request: Request) -> str:
    """Authenticate Bearer token or session cookie without holding a DB session open."""
    auth_header = request.headers.get("authorization", "")
    session_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    with db_mod.session_scope() as db:
        if auth_header.lower().startswith("bearer "):
            raw_token = auth_header[7:].strip()
            user = authenticate_bearer_token(db, raw_token)
            if user is not None:
                return user.id
            raise TwiggyError(UNAUTHORIZED, "Invalid or revoked bearer token.", 401)
        uid = verify_session_token(session_cookie)
        if uid is not None and get_user_by_id(db, uid) is not None:
            return uid
    raise TwiggyError(UNAUTHORIZED, "Authentication required.", 401)


@app.get("/api/orders/{order_id}/stream")
async def stream_order_status(
    order_id: str,
    request: Request,
    interval_seconds: float = Query(default=2.0, ge=0.1, le=10.0),
    max_seconds: float = Query(default=20.0, ge=0.2, le=45.0),
) -> StreamingResponse:
    """Short-lived SSE stream emitting order lifecycle changes; client reconnects (G3)."""
    user_id = _resolve_authenticated_user_id(request)
    with db_mod.session_scope() as db:
        user = get_user_by_id(db, user_id)
        if user is None:
            raise TwiggyError(UNAUTHORIZED, "Authentication required.", 401)
        initial_view = track_order(db, user, order_id)

    async def event_stream():
        yield f"retry: {int(interval_seconds * 1000)}\n"
        yield _format_sse("status", initial_view.model_dump(mode="json"))
        if initial_view.status in ("DELIVERED", "CANCELLED"):
            yield _format_sse(
                "end",
                {
                    "order_id": initial_view.order_id,
                    "status": initial_view.status,
                    "terminal": True,
                },
            )
            return

        last_sig = (
            initial_view.status,
            initial_view.minutes_remaining,
            initial_view.cancellable,
        )
        deadline = time.monotonic() + max_seconds
        try:
            while time.monotonic() < deadline:
                if await request.is_disconnected():
                    return
                remaining = deadline - time.monotonic()
                await asyncio.sleep(min(interval_seconds, max(0.05, remaining)))
                with db_mod.session_scope() as db:
                    user = get_user_by_id(db, user_id)
                    if user is None:
                        return
                    current = track_order(db, user, order_id)

                sig = (current.status, current.minutes_remaining, current.cancellable)
                if sig != last_sig:
                    last_sig = sig
                    yield _format_sse("status", current.model_dump(mode="json"))

                if current.status in ("DELIVERED", "CANCELLED"):
                    yield _format_sse(
                        "end",
                        {
                            "order_id": current.order_id,
                            "status": current.status,
                            "terminal": True,
                        },
                    )
                    return

            yield _format_sse(
                "reconnect",
                {
                    "order_id": order_id,
                    "status": last_sig[0],
                    "terminal": False,
                },
            )
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Encode an SSE frame cleanly with UTF-8 JSON."""
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


def _build_asgi_httpx_factory(base_url: str = "http://testserver") -> Any:
    """Create an httpx2 AsyncClient factory bound to our in-process ASGI app."""

    def factory(**kwargs: Any) -> httpx2.AsyncClient:
        kwargs.setdefault("timeout", httpx2.Timeout(30.0, read=None))
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url=base_url,
            **kwargs,
        )

    return factory


def _resolve_chat_mcp_target(request: Request) -> tuple[str, Any | None]:
    """Select the MCP URL and optional ASGI transport when targeting our own host."""
    custom_factory = getattr(app.state, "mcp_httpx_client_factory", None)
    if custom_factory is not None:
        return get_settings().mcp_url, custom_factory
    mcp_url = get_settings().mcp_url
    parsed = urlparse(mcp_url)
    req_host = (request.url.hostname or "").lower()
    mcp_host = (parsed.hostname or "").lower()
    if req_host == "testserver":
        return "http://testserver/mcp", _build_asgi_httpx_factory("http://testserver")
    # Same-host ASGI transport still traverses FastMCP HTTP /mcp + Bearer auth
    # while eliminating redundant external Vercel serverless hops inside 60s maxDuration.
    if req_host and mcp_host and req_host == mcp_host:
        origin = f"{parsed.scheme}://{parsed.netloc}"
        return mcp_url, _build_asgi_httpx_factory(origin)
    return mcp_url, None


_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)


def _attach_mcp_cookie(
    request: Request,
    response: Response,
    cookie_to_set: str | None,
) -> None:
    """Persist the per-session web MCP bearer cookie when newly minted."""
    if cookie_to_set is None:
        return
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    response.set_cookie(
        key=MCP_SESSION_COOKIE_NAME,
        value=cookie_to_set,
        httponly=True,
        samesite="lax",
        secure=(proto == "https"),
        max_age=60 * 60 * 24 * 7,
        path="/",
    )


def _resolve_web_mcp_auth(
    request: Request,
    db: Session,
) -> tuple[User, str, str | None]:
    """Authenticate caller via Bearer/cookie and mint/reuse a web MCP bearer token."""
    auth_header = request.headers.get("authorization", "")
    session_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    mcp_cookie = request.cookies.get(MCP_SESSION_COOKIE_NAME)

    user: User | None = None
    raw_bearer: str | None = None
    cookie_to_set: str | None = None

    if auth_header.lower().startswith("bearer "):
        candidate = auth_header[7:].strip()
        user = authenticate_bearer_token(db, candidate)
        if user is None:
            raise TwiggyError(UNAUTHORIZED, "Invalid or revoked bearer token.", 401)
        raw_bearer = candidate
    else:
        uid = verify_session_token(session_cookie)
        if uid is not None:
            user = get_user_by_id(db, uid)

    if user is None:
        raise TwiggyError(UNAUTHORIZED, "Authentication required.", 401)

    if raw_bearer is None:
        if mcp_cookie:
            cookie_user = authenticate_bearer_token(db, mcp_cookie)
            if cookie_user is not None and cookie_user.id == user.id:
                raw_bearer = mcp_cookie
        if raw_bearer is None:
            raw_bearer, _ = issue_api_token(db, user.id, label="web-genie")
            cookie_to_set = raw_bearer

    return user, raw_bearer, cookie_to_set


def _resolve_chat_context(
    request: Request,
    payload: ChatRequest,
) -> tuple[dict[str, Any], str, str | None, str, list[dict[str, str]]]:
    """Authenticate caller, mint/reuse web MCP bearer token, and load chat history."""
    with db_mod.session_scope() as db:
        user, raw_bearer, cookie_to_set = _resolve_web_mcp_auth(request, db)
        chat_session = get_or_create_chat_session(db, user.id, payload.session_id)
        if payload.history is not None:
            history = [
                {"role": msg.role, "content": msg.content}
                for msg in payload.history
            ]
        else:
            history = list(chat_session.messages or [])

        learn_preferences_from_message(db, user.id, payload.message)
        prefs_summary = format_preference_memory(get_user_preferences(db, user.id))
        context_hint = format_context_hint(db, user)

        user_snapshot = {
            "id": user.id,
            "city": user.city,
            "diet": user.diet,
            "allergens": list(user.allergens or []),
            "budget": user.budget,
            "address": user.address,
            "preferences": prefs_summary,
            "context": context_hint,
        }
        return user_snapshot, raw_bearer, cookie_to_set, chat_session.id, history


def _validate_preview_for_quick_place(
    db: Session,
    *,
    user_id: str,
    messages: list[dict[str, str]],
    explicit_conf_id: str | None,
) -> tuple[Confirmation | None, bool, str]:
    """Verify the previous assistant turn was an active preview for the current cart."""
    if not messages or messages[-1].get("role") != "assistant":
        return None, False, "Please preview your order first before placing it."

    last_text = str(messages[-1].get("content") or "")
    last_lower = last_text.lower()
    match = _UUID_RE.search(last_text)
    if match is None:
        return None, False, "Please preview your order first before placing it."

    conf_id = match.group(0)
    if explicit_conf_id and explicit_conf_id.strip() != conf_id:
        return None, False, "Your order preview changed. Please preview your order again."

    # Verify the previous assistant message genuinely looks like an order preview.
    preview_signals = ("preview", "ref:", "confirmation", "total", "place your order", "confirm")
    if not any(sig in last_lower for sig in preview_signals):
        return None, False, "Please preview your order first before placing it."

    try:
        conf = get_usable_confirmation(db, user_id=user_id, confirmation_id=conf_id)
    except TwiggyError as exc:
        return None, False, f"{exc.message} Please preview your order again."

    cart = load_user_cart(db, user_id)
    if cart is None or not cart.items:
        return None, False, "Your cart is empty. Add items and preview your order first."

    sorted_items = sorted(cart.items, key=lambda item: item.dish_id)
    current_hash = compute_cart_hash(user_id, sorted_items[0].dish.restaurant_id, sorted_items)
    if conf.cart_hash != current_hash:
        return None, False, "Your cart changed after the last preview. Please preview your order again."

    threshold = get_settings().high_value_threshold
    user_was_asked_hv = any(
        marker in last_lower
        for marker in ("2000", "2,000", "high-value", "high value", "acknowledge")
    )
    return conf, (bool(conf.requires_high_value_ack or conf.total > threshold) and user_was_asked_hv), ""


@app.get("/api/llm/status", response_model=LLMStatusResponse)
def get_llm_status(db: Session = Depends(db_mod.get_db)) -> LLMStatusResponse:
    """Report live LLM provider configuration and DB cooldown status (zero secrets)."""
    now_utc = datetime.now(timezone.utc)
    providers_cfg = resolve_llm_providers(include_unconfigured=True)
    active_cooldowns = get_active_cooldowns(db, now=now_utc)

    items: list[LLMProviderStatus] = []
    available_count = 0
    configured_count = 0
    cooldown_times: list[datetime] = []

    for cfg in providers_cfg:
        if not cfg.api_key:
            items.append(
                LLMProviderStatus(
                    name=cfg.name,
                    model=cfg.model,
                    base_url=cfg.base_url,
                    configured=False,
                    status="unconfigured",
                    cooling_down_until=None,
                    reason=None,
                )
            )
            continue

        configured_count += 1
        cd = active_cooldowns.get(cfg.name)
        if cd is not None:
            until_utc = normalize_utc(cd.cooldown_until)
            cooldown_times.append(until_utc)
            items.append(
                LLMProviderStatus(
                    name=cfg.name,
                    model=cfg.model,
                    base_url=cfg.base_url,
                    configured=True,
                    status="cooling_down",
                    cooling_down_until=until_utc,
                    reason=cd.reason or None,
                )
            )
        else:
            available_count += 1
            items.append(
                LLMProviderStatus(
                    name=cfg.name,
                    model=cfg.model,
                    base_url=cfg.base_url,
                    configured=True,
                    status="available",
                    cooling_down_until=None,
                    reason=None,
                )
            )

    degraded_mode = available_count == 0
    next_available = min(cooldown_times) if (degraded_mode and cooldown_times) else None
    return LLMStatusResponse(
        degraded_mode=degraded_mode,
        available_count=available_count,
        configured_count=configured_count,
        next_available_at=next_available,
        providers=items,
    )


@app.post("/api/ui/mcp-action")
async def run_ui_mcp_action(
    payload: QuickActionRequest,
    request: Request,
) -> JSONResponse:
    """Execute UI chips and degraded-mode buttons directly via `/mcp` with ZERO LLM calls."""
    with db_mod.session_scope() as db:
        user, bearer_token, cookie_to_set = _resolve_web_mcp_auth(request, db)
        user_id = user.id
        chat_session = get_or_create_chat_session(db, user_id, payload.session_id)
        session_id = chat_session.id
        messages = list(chat_session.messages or [])

        place_conf: Confirmation | None = None
        can_ack_hv = False
        place_block_reason = ""
        if payload.action == "place_order":
            place_conf, can_ack_hv, place_block_reason = _validate_preview_for_quick_place(
                db,
                user_id=user_id,
                messages=messages,
                explicit_conf_id=payload.confirmation_id,
            )

    mcp_url, httpx_factory = _resolve_chat_mcp_target(request)
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    cart_data: dict[str, Any] | None = None
    order_data: dict[str, Any] | None = None
    preview_data: dict[str, Any] | None = None
    menu_data: dict[str, Any] | None = None
    requires_high_value_ack = False
    ok = True
    reply = ""
    user_turn_label = ""
    should_record_turn = True

    if payload.action == "place_order":
        user_turn_label = "Yes, place order"
        if place_conf is None:
            ok = False
            reply = place_block_reason
            should_record_turn = False
        else:
            threshold = get_settings().high_value_threshold
            needs_hv = bool(place_conf.requires_high_value_ack or place_conf.total > threshold)
            if needs_hv and not can_ack_hv:
                ok = False
                requires_high_value_ack = True
                reply = (
                    f"Order preview (`Ref: {place_conf.id}`) totals ₹{place_conf.total}, "
                    f"which exceeds ₹{threshold} (high-value threshold). Please confirm explicitly to place it."
                )
                with db_mod.session_scope() as save_db:
                    append_chat_turn(
                        save_db,
                        session_id=session_id,
                        user_id=user_id,
                        user_message=user_turn_label,
                        assistant_message=reply,
                    )
                resp = JSONResponse(
                    content={
                        "ok": False,
                        "action": payload.action,
                        "session_id": session_id,
                        "reply": reply,
                        "requires_high_value_ack": True,
                        "confirmation_id": place_conf.id,
                        "tool_calls": [],
                        "tool_results": [],
                    }
                )
                _attach_mcp_cookie(request, resp, cookie_to_set)
                return resp

            args: dict[str, Any] = {"confirmation_id": place_conf.id}
            if needs_hv and can_ack_hv:
                args["acknowledge_high_value"] = True
            async with TwiggyMCPClient(
                bearer_token=bearer_token,
                mcp_url=mcp_url,
                httpx_client_factory=httpx_factory,
            ) as mcp_client:
                tc_id = "ui_place_1"
                tool_calls.append({"id": tc_id, "name": "place_order", "arguments": args})
                res = await mcp_client.call_tool("place_order", args)
                tool_results.append(
                    {
                        "id": tc_id,
                        "name": "place_order",
                        "summary": res.text,
                        "is_error": res.is_error,
                        "latency_ms": res.latency_ms,
                    }
                )
                ok = not res.is_error
                reply = res.text
                if ok and res.structured is not None:
                    order_data = res.structured
                    cart_data = {
                        "items": [],
                        "item_count": 0,
                        "subtotal": 0,
                        "delivery_fee": 0,
                        "total": 0,
                        "eta_minutes": 0,
                        "warnings": [],
                    }

    elif payload.action == "view_cart":
        user_turn_label = "View cart"
        async with TwiggyMCPClient(
            bearer_token=bearer_token,
            mcp_url=mcp_url,
            httpx_client_factory=httpx_factory,
        ) as mcp_client:
            tc_id = "ui_cart_1"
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
            ok = not res.is_error
            reply = res.text
            if ok and res.structured is not None:
                cart_data = res.structured

    elif payload.action == "track_order":
        user_turn_label = "Track order"
        async with TwiggyMCPClient(
            bearer_token=bearer_token,
            mcp_url=mcp_url,
            httpx_client_factory=httpx_factory,
        ) as mcp_client:
            tc_id = "ui_track_1"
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
            ok = not res.is_error
            reply = res.text
            if ok and res.structured is not None:
                order_data = res.structured

    elif payload.action == "get_menu":
        if not payload.restaurant_id:
            raise TwiggyError(VALIDATION_ERROR, "restaurant_id is required.", status_code=400)
        should_record_turn = False
        async with TwiggyMCPClient(
            bearer_token=bearer_token,
            mcp_url=mcp_url,
            httpx_client_factory=httpx_factory,
        ) as mcp_client:
            args = {"restaurant_id": payload.restaurant_id}
            tc_id = "ui_menu_1"
            tool_calls.append({"id": tc_id, "name": "get_menu", "arguments": args})
            res = await mcp_client.call_tool("get_menu", args)
            tool_results.append(
                {
                    "id": tc_id,
                    "name": "get_menu",
                    "summary": res.text,
                    "is_error": res.is_error,
                    "latency_ms": res.latency_ms,
                }
            )
            ok = not res.is_error
            reply = res.text
            if ok and res.structured is not None:
                menu_data = res.structured

    elif payload.action == "add_and_preview":
        if not payload.dish_id:
            raise TwiggyError(VALIDATION_ERROR, "dish_id is required.", status_code=400)
        user_turn_label = f"Add {payload.quantity}× item {payload.dish_id} and preview order"
        async with TwiggyMCPClient(
            bearer_token=bearer_token,
            mcp_url=mcp_url,
            httpx_client_factory=httpx_factory,
        ) as mcp_client:
            add_args = {"dish_id": payload.dish_id, "quantity": payload.quantity}
            tool_calls.append({"id": "ui_add_1", "name": "add_to_cart", "arguments": add_args})
            add_res = await mcp_client.call_tool("add_to_cart", add_args)
            tool_results.append(
                {
                    "id": "ui_add_1",
                    "name": "add_to_cart",
                    "summary": add_res.text,
                    "is_error": add_res.is_error,
                    "latency_ms": add_res.latency_ms,
                }
            )
            if add_res.is_error:
                ok = False
                reply = add_res.text
                should_record_turn = False
            else:
                cart_data = add_res.structured
                tool_calls.append({"id": "ui_prev_2", "name": "preview_order", "arguments": {}})
                prev_res = await mcp_client.call_tool("preview_order", {})
                tool_results.append(
                    {
                        "id": "ui_prev_2",
                        "name": "preview_order",
                        "summary": prev_res.text,
                        "is_error": prev_res.is_error,
                        "latency_ms": prev_res.latency_ms,
                    }
                )
                ok = not prev_res.is_error
                if ok and prev_res.structured is not None:
                    preview_data = prev_res.structured
                    conf_id = preview_data.get("confirmation_id", "")
                    total = preview_data.get("total", 0)
                    eta = preview_data.get("eta_minutes", 0)
                    items_txt = ", ".join(
                        f"{it['quantity']}× {it.get('name') or it.get('dish_name', '')} (₹{it['line_total']})"
                        for it in (preview_data.get("items") or [])
                    )
                    warn_list = list(preview_data.get("warnings") or [])
                    if preview_data.get("requires_high_value_ack"):
                        requires_high_value_ack = True
                    warn_line = f"\nWarnings: {'; '.join(warn_list)}" if warn_list else ""
                    reply = (
                        f"Order preview from **{preview_data.get('restaurant_name', '')}**: "
                        f"{items_txt}. Subtotal ₹{preview_data.get('subtotal', 0)} + delivery ₹{preview_data.get('delivery_fee', 0)} = "
                        f"**₹{total}** (ETA {eta} min).{warn_line}\n"
                        f"Click **Yes, place order** when you want to place it. `Ref: {conf_id}`"
                    )
                else:
                    reply = prev_res.text

    if should_record_turn and reply:
        with db_mod.session_scope() as save_db:
            append_chat_turn(
                save_db,
                session_id=session_id,
                user_id=user_id,
                user_message=user_turn_label or payload.action,
                assistant_message=reply,
            )

    resp = JSONResponse(
        content={
            "ok": ok,
            "action": payload.action,
            "session_id": session_id,
            "reply": reply,
            "requires_high_value_ack": requires_high_value_ack,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "cart": cart_data,
            "order": order_data,
            "preview": preview_data,
            "menu": menu_data,
        }
    )
    _attach_mcp_cookie(request, resp, cookie_to_set)
    return resp


@app.get("/api/chat/session/{session_id}", response_model=ChatSessionResponse)
def get_chat_history(
    session_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(db_mod.get_db),
) -> ChatSessionResponse:
    """Return saved multi-turn chat history owned by the authenticated user."""
    row = get_chat_session(db, user.id, session_id)
    msgs = [
        ChatHistoryMessage(role=entry["role"], content=entry["content"])
        for entry in (row.messages or [])
        if entry.get("role") in ("user", "assistant") and entry.get("content")
    ]
    return ChatSessionResponse(
        session_id=row.id,
        messages=msgs,
        updated_at=row.updated_at,
    )


@app.post("/api/chat")
async def chat_with_genie(
    payload: ChatRequest,
    request: Request,
) -> StreamingResponse:
    """Stream Genie's MCP-backed tool calls and final reply over Server-Sent Events."""
    clean_message = payload.message.strip()
    if not clean_message:
        raise TwiggyError(VALIDATION_ERROR, "Message cannot be empty.", status_code=400)

    user_snapshot, bearer_token, cookie_to_set, session_id, history = (
        _resolve_chat_context(request, payload)
    )
    mcp_url, httpx_factory = _resolve_chat_mcp_target(request)
    llm_client = getattr(app.state, "llm_client", None)

    async def event_stream():
        yield _format_sse("session", {"session_id": session_id})
        async for event in run_genie_turn(
            user=user_snapshot,
            bearer_token=bearer_token,
            message=clean_message,
            history=history,
            session_id=session_id,
            llm_client=llm_client,
            mcp_url=mcp_url,
            httpx_client_factory=httpx_factory,
        ):
            if event["event"] == "done":
                reply = str(event["data"].get("reply") or "")
                with db_mod.session_scope() as save_db:
                    append_chat_turn(
                        save_db,
                        session_id=session_id,
                        user_id=user_snapshot["id"],
                        user_message=clean_message,
                        assistant_message=reply,
                    )
            yield _format_sse(event["event"], event["data"])

    response = StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    _attach_mcp_cookie(request, response, cookie_to_set)
    return response


# Mount FastMCP at root after all REST routes so /mcp handles Streamable HTTP directly.
app.mount("/", mcp_app)
