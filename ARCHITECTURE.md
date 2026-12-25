# Twiggy Genie — Architecture

```
 Any MCP client (Claude Desktop / Cursor / Inspector / graders)      Browser (public/index.html)
        | Bearer token                                                   | session cookie
        v                                                                v
   /mcp  FastMCP (stateless HTTP)  <---- MCP client over HTTP ----  /api/chat (Genie loop, Groq LLM)
        \                                                          
         +--> twiggy/services + twiggy/policy  <-- REST routes (/api/*)
                         |
                   Neon Postgres (SQLAlchemy)
```
All on Vercel (FastAPI app.py). One repo, one deploy.

## Why this shape
- Genie talks to the same /mcp server external assistants use, so the tools are tested by our own agent.
- Guardrails live in services/policy, below the MCP layer: no client (Genie, Claude, grader) can bypass them.
- Stateless MCP + lazy simulator fit serverless (no timers, no in-memory sessions).

## Data model
See `docs/DATASET.md` (schema decisions) plus:
- `chat_sessions` (`id`, `user_id`, `messages`, `created_at`, `updated_at`) in `twiggy/models.py` for serverless multi-turn Genie conversation history scoped per user.
- `user_preferences` (`user_id`, `favorite_cuisines`, `disliked_items`, `spice_preference`, `notes`, `recent_dishes`, `order_count`, `updated_at`) for cross-session soft preference memory (G2).

## Confirmation id (walkthrough Q1)
Created only by `preview_order` (`twiggy/policy/confirmation.py`); bound to `user_id + cart_hash + total + expires_at (5 min)`; single-use; verified and atomically marked `used_at` in SQL inside `place_order`. A prompt or model cannot forge, reuse, share across users, or carry it across a changed cart.

## Guardrail pipeline
Enforced in `twiggy/policy/` and invoked by `twiggy/services/` below both REST and `/mcp`:
1. **Allergens (`policy/allergens.py`, `policy/checks.py`)**: canonicalizes user & dish allergens (`dairy`, `egg`, `gluten`, `peanut`, `shellfish`, `soy`, `tree_nut`) across plurals/synonyms and applies a dish-name word/bigram second net even if metadata is empty.
2. **Diet ladder (`policy/diet.py`)**: `nonveg < eggetarian < veg < jain`; `stricter_diet()` merges profile diet with per-request `veg_only` / `extra_diet` and never relaxes the saved profile.
3. **Catalog & cart (`services/catalog.py`, `services/cart.py`)**: excludes closed restaurants (`is_open=false`) by default, blocks adding from or ordering at closed restaurants (`RESTAURANT_CLOSED`), enforces single-restaurant carts (`CART_RESTAURANT_MISMATCH`), item bounds (`0..10`), and re-validates every cart item on add, preview, and place.
4. **High-value & budget (`services/cart.py`, `services/orders.py`)**: flags `over_budget` without silently trimming items; orders > ₹2,000 require `acknowledge_high_value=true` (`HIGH_VALUE_ACK_REQUIRED`) without burning the confirmation ID.
5. **Prompt-injection defense (`policy/injection.py`)**: `seed.py` flags suspicious restaurant descriptions (`description_suspicious=true`), and tool/API outputs expose descriptions only as `untrusted_description` (withholding suspicious ones as `[description withheld: suspicious]`).

## MCP server (`twiggy/mcp_server.py`)
FastMCP (`stateless_http=True`, `json_response=True`) mounted at `/mcp` with `TwiggyTokenVerifier` (SHA-256 lookup in `api_tokens`). Exposes the 8 typed tools (`search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`) with Pydantic input validation, `output_schema`, `ToolResult` (`content` + `structured_content`), and `ToolError("CODE: message")` error propagation.

## Genie agent (`twiggy/agent/` + `POST /api/chat`)
- **MCP-only tool execution (`agent/mcp_client.py`)**: Genie connects to `/mcp` using FastMCP `Client` (`StreamableHttpTransport` + `BearerAuth`). Browser cookie sessions automatically mint/reuse an HTTP-only `twiggy_mcp_token` cookie; Bearer callers reuse their own token. Tool schemas are unwrapped (`anyOf` nullable fields simplified) and `get_menu` results compacted to stay inside Groq free-tier 8,000 TPM limits.
- **Groq client (`agent/llm.py`)**: Uses `openai.AsyncOpenAI` against `https://api.groq.com/openai/v1` (`openai/gpt-oss-120b` primary, `openai/gpt-oss-20b` fallback). Handles HTTP 429 (`Retry-After` / `x-ratelimit-reset-tokens` backoff with fast fallback when wait > 5s), transient network/5xx errors, and Groq 400 `tool_use_failed` retries/fallback while tracking token usage.
- **Tool loop & SSE (`agent/loop.py`, `app.py`)**: Bounded to `llm_max_steps = 8` (`temperature = 0.1`), emitting SSE `session`, `tool_call`, `tool_result`, `cart`, `order`, `token`, and `done` frames. Final step enforces `tool_choice="none"` while keeping tool definitions schema-valid.

## Ask vs act (walkthrough Q2)
Encoded in `twiggy/agent/prompt.py` and verified across multi-turn flows:
1. **Ask ONE clarifying question** only when the request lacks actionable cues (e.g., `"something nice"`, `"order food"`) or when `"make it two"` arrives with an empty cart (`view_cart`) and no dish in prior turns. Never ask for `city`, `diet`, `allergens`, or `budget` already present in the caller's profile.
2. **Act immediately** when intent is actionable (dish, cuisine, meal, spice, ETA, or price constraint): call `search_restaurants` (or `get_menu` when a restaurant ID is given), pick the highest-rated eligible match within budget (accounting for the ₹30 delivery fee), call `add_to_cart` and `preview_order` right away, and mention alternative variants briefly.
3. **Preview before place**: Genie shows the itemized preview (`Ref: <confirmation_id>`, total, ETA, warnings) and waits for explicit confirmation (`"yes"`, `"confirm"`), re-asking plainly when `requires_high_value_ack` (> ₹2,000) or `over_budget` is triggered.

## ETA
`eta = max(prep_minutes in cart) + ceil(haversine_km / AVG_SPEED_KMPH * 60) + HANDOFF_MIN` (`avg_speed_kmph = 20.0`, `handoff_minutes = 5`, `delivery_fee_rupees = 30` in `twiggy/config.py`). Uses `user.lat`/`user.lng` when set, else the city centroid (mean restaurant coordinates for `user.city`).

## Simulator & live SSE tracking (G3)
Lazy status computed on read from `(now - placed_at) * SIM_SPEED`:
- `0 .. min(30s, 10% ETA)` -> `PLACED` (cancellable)
- `.. min(120s, 25% ETA)` -> `ACCEPTED` (cancellable)
- `.. 60% ETA` -> `PREPARING`
- `.. 100% ETA` -> `OUT_FOR_DELIVERY`
- `>= 100% ETA` -> `DELIVERED`
Cancellation sets `cancelled_at` (`CANCELLED`) and is rejected (`NOT_CANCELLABLE`) once status reaches `PREPARING` or later.
`GET /api/orders/{order_id}/stream` runs a short-lived SSE loop (`<= 20s`, within Vercel's 60s limit) emitting `status`, `reconnect`, and terminal `end` events; `public/index.html` connects via `EventSource` and auto-reconnects until `DELIVERED` or `CANCELLED`.

## Preference memory (G2)
`twiggy/services/preferences.py` captures soft preferences deterministically from explicit chat cues (`"remember ..."`, `"I prefer mild/spicy"`, `"I dislike ..."`, liked cuisines) and completed orders (`place_order()`), exposing `GET/PATCH/DELETE /api/preferences`. Non-empty memory is appended as a compact one-line soft hint in Genie's system prompt; current-turn instructions always override it, and `twiggy/policy/` guardrails never relax.

## Trade-offs / limitations
(Fill in as built.)
