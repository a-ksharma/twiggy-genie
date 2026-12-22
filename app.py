"""FastAPI entrypoint for Twiggy Genie (REST API + static UI + mounted /mcp).

How this works / why:
- Single ASGI app (`app`) deployed on Vercel and run locally via `uvicorn app:app`.
- Exposes `/health` (with live DB ping), auth & profile routes (`/api/auth/*`,
  `/api/me`), and serves `public/index.html` at `/` for local dev.
- Mounts FastMCP's stateless Streamable HTTP app at `/mcp` with `mcp_app.lifespan`
  so external MCP clients and Genie (Day 4) hit the exact same endpoint.
- Converts `TwiggyError` domain exceptions into structured JSON responses.
"""

from pathlib import Path

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session

import twiggy.db as db_mod
from twiggy.errors import UNAUTHORIZED, TwiggyError
from twiggy.mcp_server import create_mcp_http_app
from twiggy.models import User
from twiggy.schemas import (
    CreatedTokenResponse,
    CreateTokenRequest,
    HealthResponse,
    LoginRequest,
    ProfileUpdateRequest,
    SignupRequest,
    TokenMetadataResponse,
    UserProfileResponse,
)
from twiggy.services.auth import (
    SESSION_COOKIE_NAME,
    authenticate_bearer_token,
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

PUBLIC_INDEX = Path(__file__).resolve().parent / "public" / "index.html"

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
    """Clear the browser session cookie."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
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


# Mount FastMCP at root after all REST routes so /mcp handles Streamable HTTP directly.
app.mount("/", mcp_app)
