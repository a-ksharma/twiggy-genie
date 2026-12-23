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
Created only by preview_order; bound to user + cart hash + expiry; single-use; verified in a DB transaction by place_order. A prompt or model cannot forge, reuse, or carry it across a changed cart.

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
