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
- `llm_cooldowns` (`provider_name`, `model`, `cooldown_until`, `reason`, `updated_at`) to coordinate daily/hard rate-limit cooldowns across Vercel serverless instances.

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
- **Groq client (`agent/llm.py`)**: Uses `openai.AsyncOpenAI` against `https://api.groq.com/openai/v1` (`openai/gpt-oss-120b` primary, `openai/gpt-oss-20b` fallback). Handles HTTP 429 (`Retry-After` / `x-ratelimit-reset-tokens` backoff with fast fallback when wait > 2.5s or `x-should-retry: false`, plus per-turn model cooldown), transient network/5xx errors, and Groq 400 `tool_use_failed` retries/fallback while tracking token usage.
- **Tool loop & SSE (`agent/loop.py`, `app.py`)**: Bounded to `llm_max_steps = 8` (`temperature = 0.1`), forces `tool_choice="none"` after 3 search/menu calls or 35s elapsed, compacts older search outputs in history, supports parallel tool calls in one round, ensures `Ref: <confirmation_id>` is always persisted on preview replies, and emits SSE `session`, `tool_call`, `tool_result`, `cart`, `order`, `degraded`, `token`, and `done` frames.

## LLM resilience
- **Same model family first (`LLM_PROVIDERS`)**: Rotates across `GROQ,GROQ_2,GROQ_FAST,GROQ_2_FAST,GROQ_QWEN,GROQ_2_QWEN,OPENROUTER` using the OpenAI SDK (`base_url` + key + model per provider, skipping missing keys). Exhausting `openai/gpt-oss-120b` across multiple free Groq orgs before stepping down to `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, and finally `openrouter/free` keeps prompting, JSON tool calls, and confirmation behavior uniform.
- **Per-provider timeout, failover & shared Neon cooldowns (`agent/llm.py`)**: `20s` per-provider timeout; fails over on `429`, `5xx`, network/timeout errors, empty completions, and malformed/unknown streamed tool calls. Transient `429`s retry once briefly; daily-limit `429`s (`x-should-retry: false`, zero remaining requests, or large `retry-after`) upsert `llm_cooldowns` in Neon Postgres so every serverless cold start skips cooled providers until `cooldown_until`.
- **LLM call reduction & zero-LLM UI chips (`POST /api/ui/mcp-action`)**: Standard 2-turn order flows previously spent 6–9+ LLM calls when omitting `Ref: <confirmation_id>` or calling extra `view_cart` / `place_order` confirmation turns. `add_to_cart` returns the complete cart (eliminating extra `view_cart`), `loop.py` enforces `Ref: <confirmation_id>`, and UI chips (**View cart**, **Track order**, **Yes, place order**) plus degraded-mode buttons (**Open menu**, **Add & preview**) hit `/mcp` directly with zero LLM calls while still verifying preview-before-place and >₹2,000 acknowledgement in SQL.
- **Degraded No-LLM Mode (`agent/degraded.py`)**: When every provider fails or cools down, rule parsing extracts budget, diet, spice, ETA, `no`/`bina` allergens, cuisine, and quantity, executes `/mcp` `search_restaurants` (plus broad fallback on empty matches), renders `"AI is temporarily rate-limited; basic mode active"` with retry timestamp and interactive menu/add-and-preview controls, and never places an order automatically. Public status is exposed via `GET /api/llm/status` (no secrets).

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

## Time-of-day & weather suggestions (Bonus)
`twiggy/services/suggestions.py` computes the current IST meal slot (`breakfast`, `lunch`, `evening_snacks`, `dinner`, `late_night`) and fetches current Open-Meteo weather (`temperature_2m`, `precipitation`, `weather_code` with 10-minute in-process caching and `1.2s` timeout fallback), exposing `GET /api/suggestions` and a compact `Context` hint in Genie's prompt. Every candidate dish is strictly filtered through `check_dish()` on open restaurants in `user.city` while honoring saved dislikes and budget.

## Hinglish text support (Bonus)
`twiggy/policy/allergens.py`, `twiggy/policy/diet.py`, `twiggy/services/catalog.py`, `twiggy/services/preferences.py`, and `twiggy/agent/prompt.py` support Hinglish food/spice/diet/allergen terms (`teekha`, `kam mirch`, `shakahari`, `doodh`, `singdana`, `jhinga`, `kaju`, `murgh`, `meetha`, `yaad rakhna`) across REST, `/mcp`, preference learning, and Genie replies without relaxing guardrails or changing `/mcp` schemas.

## Eval failure log (walkthrough Q3)
All 4 live evaluation runs and code fixes are documented in [`docs/EVAL_LOG.md`](docs/EVAL_LOG.md), improving end-to-end live task success from Run 1 timeouts and Run 3's Groq-capped `16/25 (64.0%)` to **Run 4's `23/25 (92.0%)` with `0` constraint violations**.

## Trade-offs / limitations
- **Groq free-tier quotas & latency**: `openai/gpt-oss-120b` (8,000 TPM) and `openai/gpt-oss-20b` are tight on free-tier TPM/RPD, triggering automatic fallback to `20b` and raising p50/p95 turn latency (`23.3s` / `34.6s` in Run 4).
- **Reasoning-model output edge cases**: `openai/gpt-oss-20b` occasionally exhausts its default `2,048` completion token budget on internal reasoning without emitting text/tool calls (Run 4 Intent #17), and `120b` can omit `Ref: <confirmation_id>` from Turn 1 preview text so Turn 2 re-previews instead of placing immediately (Run 4 Intent #2).
- **Per-instance eval limiter vs shared LLM cooldowns**: `/api/eval/token` rate limiting (`_EVAL_RATE_BUCKETS`) stays lightweight per warm instance, whereas provider rate-limit cooldowns persist in Neon (`llm_cooldowns`) and coordinate cleanly across serverless instances.
- **Lazy simulator & short SSE windows**: Order progression (`PLACED` -> `DELIVERED`) is computed lazily on read from `(now - placed_at) * SIM_SPEED` with no background workers; `GET /api/orders/{id}/stream` caps each connection at `<= 20s` (sending a `reconnect` event) to stay well below Vercel's 60s `maxDuration`.
- **Deterministic keyword search**: `catalog.py` matches filtered query tokens/stems against dish/restaurant names and cuisines using a small descriptor stopword list rather than semantic vector embeddings, keeping cold starts fast and dependencies minimal.
- **City centroid fallback**: When a user's profile has no saved `lat`/`lng`, ETA uses the mean coordinates of seeded restaurants in `user.city` instead of external geocoding.
