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
See docs/DATASET.md (schema decisions).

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

## Ask vs act (walkthrough Q2)
(Fill in from the final prompt/loop: ask ONE question only when a missing detail changes the outcome and is not in profile/request; otherwise search and act.)

## ETA
`eta = max(prep_minutes in cart) + ceil(haversine_km / AVG_SPEED_KMPH * 60) + HANDOFF_MIN` (`avg_speed_kmph = 20.0`, `handoff_minutes = 5`, `delivery_fee_rupees = 30` in `twiggy/config.py`). Uses `user.lat`/`user.lng` when set, else the city centroid (mean restaurant coordinates for `user.city`).

## Simulator
Lazy status computed on read from `(now - placed_at) * SIM_SPEED`:
- `0 .. min(30s, 10% ETA)` -> `PLACED` (cancellable)
- `.. min(120s, 25% ETA)` -> `ACCEPTED` (cancellable)
- `.. 60% ETA` -> `PREPARING`
- `.. 100% ETA` -> `OUT_FOR_DELIVERY`
- `>= 100% ETA` -> `DELIVERED`
Cancellation sets `cancelled_at` (`CANCELLED`) and is rejected (`NOT_CANCELLABLE`) once status reaches `PREPARING` or later.

## Trade-offs / limitations
(Fill in as built.)
