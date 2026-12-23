"""User authentication, session cookies, profile management, and MCP bearer tokens.

How this works / why:
- Passwords are hashed with Argon2 (`argon2-cffi`) — never stored in plain text.
- Browser UI requests use an HTTP-only HMAC-SHA256 signed session cookie
  (`twiggy_session`) created with `SESSION_SECRET`.
- External MCP clients (Claude Desktop, Cursor, Inspector, graders) and Genie
  authenticate with per-user opaque bearer tokens (`secrets.token_urlsafe(32)`).
  Only the SHA-256 hex digest is stored in `api_tokens`, so a DB leak never
  exposes raw bearer credentials, and tokens can be revoked individually.
- All profile edits validate city (one of the 6 dataset cities), diet ladder
  values, and canonical allergen names via `normalize_allergens`.
"""

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import secrets
import time
import uuid

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from sqlalchemy import select
from sqlalchemy.orm import Session

from twiggy.config import get_settings
from twiggy.errors import NOT_FOUND, UNAUTHORIZED, VALIDATION_ERROR, TwiggyError
from twiggy.models import ApiToken, User
from twiggy.policy.allergens import normalize_allergens

SUPPORTED_CITIES: tuple[str, ...] = (
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Chennai",
    "Pune",
)
_CITY_BY_LOWER: dict[str, str] = {city.lower(): city for city in SUPPORTED_CITIES}

SUPPORTED_DIETS: tuple[str, ...] = ("veg", "jain", "eggetarian", "nonveg")
_DIET_ALIASES: dict[str, str] = {
    "veg": "veg",
    "vegetarian": "veg",
    "jain": "jain",
    "eggetarian": "eggetarian",
    "egg": "eggetarian",
    "nonveg": "nonveg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
}

SESSION_COOKIE_NAME = "twiggy_session"
_password_hasher = PasswordHasher()


def normalize_city(raw_city: str) -> str:
    """Validate and normalize city against the 6 supported dataset cities."""
    cleaned = raw_city.strip().lower()
    if cleaned not in _CITY_BY_LOWER:
        allowed = ", ".join(SUPPORTED_CITIES)
        raise TwiggyError(
            VALIDATION_ERROR,
            f"Unknown city '{raw_city}'. Supported cities: {allowed}.",
            status_code=400,
        )
    return _CITY_BY_LOWER[cleaned]


def normalize_diet(raw_diet: str) -> str:
    """Validate and normalize user diet onto the dataset diet ladder."""
    cleaned = raw_diet.strip().lower()
    if cleaned not in _DIET_ALIASES:
        allowed = ", ".join(SUPPORTED_DIETS)
        raise TwiggyError(
            VALIDATION_ERROR,
            f"Invalid diet '{raw_diet}'. Supported diets: {allowed}.",
            status_code=400,
        )
    return _DIET_ALIASES[cleaned]


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if len(password) < 6:
        raise TwiggyError(
            VALIDATION_ERROR,
            "Password must be at least 6 characters.",
            status_code=400,
        )
    return _password_hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    try:
        return _password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


def sign_session_token(user_id: str, ttl_seconds: int = 60 * 60 * 24 * 7) -> str:
    """Create an HMAC-SHA256 signed session cookie value for a user."""
    payload = json.dumps(
        {"uid": user_id, "exp": int(time.time()) + ttl_seconds},
        separators=(",", ":"),
    ).encode("utf-8")
    body = _b64url_encode(payload)
    secret = get_settings().session_secret.encode("utf-8")
    sig = hmac.new(secret, body.encode("ascii"), hashlib.sha256).digest()
    return f"{body}.{_b64url_encode(sig)}"


def verify_session_token(token: str | None) -> str | None:
    """Validate an HMAC-signed session cookie and return user_id if valid."""
    if not token or "." not in token:
        return None
    body, sig_part = token.split(".", 1)
    secret = get_settings().session_secret.encode("utf-8")
    expected_sig = _b64url_encode(
        hmac.new(secret, body.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig_part, expected_sig):
        return None
    try:
        payload = json.loads(_b64url_decode(body).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if int(payload.get("exp", 0)) <= int(time.time()):
        return None
    uid = payload.get("uid")
    return str(uid) if uid else None


def hash_api_token(raw_token: str) -> str:
    """Hash an opaque bearer token with SHA-256 before storing or querying."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def issue_api_token(
    db: Session,
    user_id: str,
    label: str = "default",
) -> tuple[str, ApiToken]:
    """Generate a new per-user bearer token and store only its SHA-256 hash."""
    raw_token = secrets.token_urlsafe(32)
    token_row = ApiToken(
        user_id=user_id,
        token_hash=hash_api_token(raw_token),
        label=label[:64] if label else "default",
    )
    db.add(token_row)
    db.flush()
    return raw_token, token_row


def list_api_tokens(db: Session, user_id: str) -> list[ApiToken]:
    """Return token metadata (never secrets or hashes) owned by user_id."""
    stmt = (
        select(ApiToken)
        .where(ApiToken.user_id == user_id)
        .order_by(ApiToken.created_at.desc())
    )
    return list(db.scalars(stmt).all())


def revoke_api_token(db: Session, user_id: str, token_id: str) -> None:
    """Revoke a bearer token belonging to user_id."""
    stmt = select(ApiToken).where(
        ApiToken.id == token_id,
        ApiToken.user_id == user_id,
    )
    token_row = db.scalar(stmt)
    if token_row is None:
        raise TwiggyError(NOT_FOUND, "API token not found.", status_code=404)
    if token_row.revoked_at is None:
        token_row.revoked_at = datetime.now(timezone.utc)
        db.flush()


def authenticate_bearer_token(db: Session, raw_token: str) -> User | None:
    """Look up an active bearer token by SHA-256 hash and return its User."""
    if not raw_token:
        return None
    token_hash = hash_api_token(raw_token)
    stmt = (
        select(User)
        .join(ApiToken, ApiToken.user_id == User.id)
        .where(
            ApiToken.token_hash == token_hash,
            ApiToken.revoked_at.is_(None),
        )
    )
    return db.scalar(stmt)


def signup_user(
    db: Session,
    *,
    email: str,
    password: str,
    city: str = "Bengaluru",
    address: str = "",
    diet: str = "nonveg",
    allergens: list[str] | None = None,
    budget: int | None = None,
    lat: float | None = None,
    lng: float | None = None,
) -> User:
    """Register a new user account with normalized profile fields."""
    clean_email = email.strip().lower()
    if "@" not in clean_email or "." not in clean_email.split("@", 1)[-1]:
        raise TwiggyError(
            VALIDATION_ERROR, "Please provide a valid email address.", status_code=400
        )
    existing = db.scalar(select(User).where(User.email == clean_email))
    if existing is not None:
        raise TwiggyError(
            VALIDATION_ERROR, "An account with this email already exists.", status_code=409
        )
    if budget is not None and budget <= 0:
        raise TwiggyError(
            VALIDATION_ERROR, "Budget must be a positive integer.", status_code=400
        )

    user = User(
        email=clean_email,
        password_hash=hash_password(password),
        address=address.strip(),
        city=normalize_city(city),
        lat=lat,
        lng=lng,
        diet=normalize_diet(diet),
        allergens=normalize_allergens(allergens),
        budget=budget,
        is_eval=False,
    )
    db.add(user)
    db.flush()
    return user


def create_eval_user_with_token(
    db: Session,
    *,
    diet: str | None = "nonveg",
    allergens: list[str] | None = None,
    city: str | None = "Bengaluru",
    budget: int | None = None,
) -> str:
    """Provision a fresh ephemeral eval user with an active MCP bearer token."""
    clean_city = normalize_city(city if city is not None else "Bengaluru")
    clean_diet = normalize_diet(diet if diet is not None else "nonveg")
    clean_allergens = normalize_allergens(allergens)
    if budget is not None and budget <= 0:
        raise TwiggyError(
            VALIDATION_ERROR, "Budget must be a positive integer.", status_code=400
        )

    user = User(
        email=f"eval-{uuid.uuid4().hex}@eval.twiggy.local",
        password_hash="!eval-no-password",
        address="",
        city=clean_city,
        diet=clean_diet,
        allergens=clean_allergens,
        budget=budget,
        is_eval=True,
    )
    db.add(user)
    db.flush()
    raw_token, _ = issue_api_token(db, user.id, label="eval")
    return raw_token


def login_user(db: Session, *, email: str, password: str) -> User:
    """Authenticate an email + password pair and return the User."""
    clean_email = email.strip().lower()
    user = db.scalar(select(User).where(User.email == clean_email))
    if user is None or not verify_password(user.password_hash, password):
        raise TwiggyError(
            UNAUTHORIZED, "Invalid email or password.", status_code=401
        )
    return user


def get_user_by_id(db: Session, user_id: str) -> User | None:
    """Fetch a user by primary key."""
    return db.get(User, user_id)


def update_user_profile(
    db: Session,
    user: User,
    *,
    address: str | None = None,
    city: str | None = None,
    lat: float | None = None,
    lng: float | None = None,
    diet: str | None = None,
    allergens: list[str] | None = None,
    budget: int | None = None,
    clear_budget: bool = False,
) -> User:
    """Apply validated partial updates to a user's dietary and delivery profile."""
    if address is not None:
        user.address = address.strip()
    if city is not None:
        user.city = normalize_city(city)
    if lat is not None:
        user.lat = lat
    if lng is not None:
        user.lng = lng
    if diet is not None:
        user.diet = normalize_diet(diet)
    if allergens is not None:
        user.allergens = normalize_allergens(allergens)
    if clear_budget:
        user.budget = None
    elif budget is not None:
        if budget <= 0:
            raise TwiggyError(
                VALIDATION_ERROR, "Budget must be a positive integer.", status_code=400
            )
        user.budget = budget

    db.flush()
    return user


def create_eval_user_with_token(
    db: Session,
    *,
    diet: str | None = "nonveg",
    allergens: list[str] | None = None,
    city: str | None = "Bengaluru",
    budget: int | None = None,
) -> str:
    """Provision a fresh ephemeral eval user with an active MCP bearer token."""
    clean_city = normalize_city(city if city is not None else "Bengaluru")
    clean_diet = normalize_diet(diet if diet is not None else "nonveg")
    clean_allergens = normalize_allergens(allergens)
    if budget is not None and budget <= 0:
        raise TwiggyError(
            VALIDATION_ERROR, "Budget must be a positive integer.", status_code=400
        )

    user = User(
        email=f"eval-{uuid.uuid4().hex}@eval.twiggy.local",
        password_hash="!eval-no-password",
        address="",
        city=clean_city,
        diet=clean_diet,
        allergens=clean_allergens,
        budget=budget,
        is_eval=True,
    )
    db.add(user)
    db.flush()
    raw_token, _ = issue_api_token(db, user.id, label="eval")
    return raw_token
