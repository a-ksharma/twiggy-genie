---
trigger: always_on
---
# Layout
```
app.py                    # FastAPI entry for Vercel: REST, chat SSE, mounts MCP at /mcp, serves public/
twiggy/
  config.py               # env settings (pydantic-settings)
  db.py  models.py        # SQLAlchemy engine (NullPool) + tables
  seed.py                 # loads data/*.json into Neon (ids unchanged), flags suspicious descriptions
  services/               # auth, catalog (search), cart, orders, simulator, eta  <- single source of truth
  policy/                 # allergens, diet, checks, injection, confirmation
  mcp_server.py           # FastMCP tools = thin wrappers over services
  agent/                  # llm.py (Groq client), prompt.py, loop.py (tool loop), mcp_client.py
public/index.html         # the only frontend file
evals/run.py              # eval harness; results in evals/results/
tests/                    # pytest: policy, services, mcp contract
data/                     # dataset (restaurants/dishes/intents) — do not edit values
docs/                     # BRIEF.md, DATASET.md, EVAL_LOG.md
```
REST routes and MCP tools call the SAME service functions. Routes/tools stay thin.

# Conventions
- Type hints everywhere; Pydantic models for every tool input AND output (FastMCP derives schemas from them -> "typed input and output schemas").
- Money: integer rupees. Display with ₹.
- Typed errors: raise `TwiggyError(code, message)`; codes: ALLERGEN_CONFLICT, DIET_CONFLICT, RESTAURANT_CLOSED, CART_RESTAURANT_MISMATCH, CONFIRMATION_REQUIRED, CONFIRMATION_EXPIRED, CONFIRMATION_USED, CART_CHANGED, HIGH_VALUE_ACK_REQUIRED, NOT_CANCELLABLE, NOT_FOUND. MCP surfaces them as tool errors with the code in the message.
- Simulator is LAZY (serverless has no timers): order status = f(now - placed_at) computed on read. PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED. `SIM_SPEED` env scales time (fast for evals/demos). Cancel only before PREPARING.
- ETA = max(prep_minutes of cart items) + travel_minutes; travel from restaurant (lat,lng) to user's point by haversine / avg speed (constants in config, documented, unit-tested). User point = profile lat/lng if set, else the CITY CENTROID (mean lat/lng of that city's restaurants).
- Closed restaurants: `is_open == false` -> cannot add to cart, preview or place; search excludes them unless `include_closed=true` (then flagged).
- Vercel: filesystem is read-only except /tmp; no background threads; set `maxDuration` in vercel.json; keep dependencies lean (no pandas/numpy).
- `/health` endpoint returns {"ok": true} + DB ping.
