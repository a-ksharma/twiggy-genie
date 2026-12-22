---
trigger: always_on
---
# Contract (graders' tests depend on this exactly)

## Eval token
`POST /api/eval/token` body `{"diet":"veg"|"jain"|"eggetarian"|"nonveg","allergens":[...],"city":"...","budget":500}` -> creates a fresh user with that profile and returns `{"token":"..."}`, usable as the MCP bearer token. Cities: Bengaluru, Mumbai, Delhi, Hyderabad, Chennai, Pune (case-insensitive; unknown city -> 400 with a helpful message). Optional/missing fields get safe defaults.

## MCP endpoint
- `/mcp`, Streamable HTTP, `FastMCP(...).http_app(path="/mcp", stateless_http=True, json_response=True)` mounted in FastAPI (pass `lifespan=mcp_app.lifespan`).
- Auth: custom FastMCP token verifier -> looks up SHA-256 of the bearer token in Neon -> returns the user id. Missing/invalid -> 401. Inside tools get the user via FastMCP's access-token helper. (Check current fastmcp docs for the exact verifier API before coding.)
- If Vercel routing blocks `/mcp`, add a rewrite in vercel.json (`/mcp` -> the mounted path). Verify with MCP Inspector on the DEPLOYED URL.

## Tools (fixed names; Pydantic input AND output models; return structured content + a short readable summary)
1. `search_restaurants` — filters: query, cuisine, veg_only, max_price, min_rating, max_eta_minutes, min_spice/max_spice, include_closed, city (default user's). Already filtered for the user's diet + allergens. Returns top N (default 5) with ETA and best-matching dishes.
2. `get_menu` — restaurant_id (e.g. R001); dishes with id, name, price, veg_type, jain_friendly, spice_level, allergens, prep_minutes, rating, `eligible` + `reason` for THIS user.
3. `add_to_cart` — dish_id (e.g. D0001), quantity; guardrails server-side; one restaurant per cart (CART_RESTAURANT_MISMATCH unless `replace_cart=true`); quantity can be changed/removed (quantity 0 removes).
4. `view_cart` — items, subtotal, delivery fee, total, ETA, warnings (over_budget, high_value).
5. `preview_order` — returns `confirmation_id`, itemized totals, ETA, `expires_at`, warnings.
6. `place_order` — requires `confirmation_id` (+ `acknowledge_high_value` when flagged).
7. `track_order` — order_id (default latest); lazy simulator status + minutes remaining.
8. `cancel_order` — order_id; only before PREPARING.
Tool descriptions say WHEN to call each tool and that place_order needs the user's explicit "yes" after a preview.

## REST (for the UI and tests)
POST /api/auth/signup | /login | /logout, GET/PATCH /api/me (address, diet, allergens, budget), POST /api/chat (SSE), GET /api/orders/{id}/stream (SSE, short-lived, client reconnects), GET /health.
