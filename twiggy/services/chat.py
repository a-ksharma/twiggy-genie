"""Multi-turn Genie chat session persistence scoped strictly by user_id.

How this works / why:
- Serverless Vercel functions have no persistent in-memory store across turns,
  so multi-turn conversation history is stored per `(session_id, user_id)` in
  the `chat_sessions` table.
- Enforces strict ownership: attempting to read or append to another user's
  `session_id` raises `NOT_FOUND` (404).
"""

from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from twiggy.errors import NOT_FOUND, VALIDATION_ERROR, TwiggyError
from twiggy.models import ChatSession, utcnow

MAX_STORED_MESSAGES = 40


def _clean_session_id(session_id: str | None) -> str:
    """Validate optional client-provided session_id or mint a new UUID."""
    if session_id is None or not session_id.strip():
        return str(uuid.uuid4())
    cleaned = session_id.strip()
    if len(cleaned) > 36:
        raise TwiggyError(
            VALIDATION_ERROR,
            "session_id cannot exceed 36 characters.",
            status_code=400,
        )
    return cleaned


def get_or_create_chat_session(
    db: Session,
    user_id: str,
    session_id: str | None = None,
) -> ChatSession:
    """Return an existing user-owned ChatSession or create a new one."""
    clean_id = _clean_session_id(session_id)
    row = db.get(ChatSession, clean_id)
    if row is not None:
        if row.user_id != user_id:
            raise TwiggyError(NOT_FOUND, "Chat session not found.", status_code=404)
        return row

    row = ChatSession(id=clean_id, user_id=user_id, messages=[])
    db.add(row)
    db.flush()
    return row


def get_chat_session(db: Session, user_id: str, session_id: str) -> ChatSession:
    """Fetch a user-owned ChatSession or raise 404 NOT_FOUND."""
    clean_id = (session_id or "").strip()
    row = db.get(ChatSession, clean_id) if clean_id else None
    if row is None or row.user_id != user_id:
        raise TwiggyError(NOT_FOUND, "Chat session not found.", status_code=404)
    return row


def append_chat_turn(
    db: Session,
    *,
    session_id: str,
    user_id: str,
    user_message: str,
    assistant_message: str,
) -> ChatSession:
    """Append a completed user+assistant turn onto the user's ChatSession."""
    row = get_or_create_chat_session(db, user_id, session_id)
    updated = list(row.messages or [])
    if user_message.strip():
        updated.append({"role": "user", "content": user_message.strip()})
    if assistant_message.strip():
        updated.append({"role": "assistant", "content": assistant_message.strip()})
    row.messages = updated[-MAX_STORED_MESSAGES:]
    row.updated_at = utcnow()
    db.flush()
    return row
