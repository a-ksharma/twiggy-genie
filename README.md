# Twiggy Genie

AI-powered food ordering commerce API, remote Streamable HTTP MCP server (`/mcp`), and web ordering assistant (**Genie**) built with Python 3.12, FastAPI, FastMCP, Neon Postgres, and Groq free-tier models on Vercel.

- **Live Web App:** https://twiggy-genie-aks.vercel.app
- **Remote MCP Endpoint:** `https://twiggy-genie-aks.vercel.app/mcp`
- **Health Check:** https://twiggy-genie-aks.vercel.app/health
- **Architecture & Walkthrough Notes:** [`ARCHITECTURE.md`](ARCHITECTURE.md)
- **Dataset & Schema Notes:** [`docs/DATASET.md`](docs/DATASET.md)
- **Evaluation Failure Log:** [`docs/EVAL_LOG.md`](docs/EVAL_LOG.md)
- **LLM Keys & Vercel Setup:** [`docs/LLM_KEYS_SETUP.md`](docs/LLM_KEYS_SETUP.md)

---

## Quick Test Token (`curl`)

Mint a fresh ephemeral user with a dietary/allergen/city profile and receive a bearer token usable for both `/mcp` and `/api/*`:

```bash
curl -sS -X POST https://twiggy-genie-aks.vercel.app/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
```

Response:

```json
{"token":"<YOUR_MCP_BEARER_TOKEN>"}
```

Supported cities (case-insensitive): `Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Chennai`, `Pune` (unknown city returns HTTP `400`). Supported diets: `veg`, `jain`, `eggetarian`, `nonveg`.

---

## Connect MCP Clients (`/mcp`)

The FastMCP server runs with `stateless_http=True` and `json_response=True` at `/mcp` and authenticates every request via `Authorization: Bearer <TOKEN>` (SHA-256 hashed in Postgres).

### 1. MCP Inspector

```bash
npx @modelcontextprotocol/inspector \
  --server-url https://twiggy-genie-aks.vercel.app/mcp \
  --transport http
```

In the Inspector UI, add the header `Authorization: Bearer <YOUR_MCP_BEARER_TOKEN>`, connect, and try:
- `get_menu` with `{"restaurant_id": "R001"}`
- `add_to_cart` with `{"dish_id": "D0001", "quantity": 1}`
- `preview_order` -> `place_order` (using the returned `confirmation_id`)

### 2. Cursor

Add to `.cursor/mcp.json` (or global Cursor MCP settings):

```json
{
  "mcpServers": {
    "twiggy-genie": {
      "url": "https://twiggy-genie-aks.vercel.app/mcp",
      "headers": {
        "Authorization": "Bearer <YOUR_MCP_BEARER_TOKEN>"
      }
    }
  }
}
```

### 3. Claude Desktop

Add to `claude_desktop_config.json` (via `mcp-remote` or Claude Desktop's remote MCP connector):

```json
{
  "mcpServers": {
    "twiggy-genie": {
      "command": "npx",
      "args": [
        "-y",
        "mcp-remote",
        "https://twiggy-genie-aks.vercel.app/mcp",
        "--header",
        "Authorization: Bearer <YOUR_MCP_BEARER_TOKEN>"
      ]
    }
  }
}
```

You can also mint/revoke personal long-lived MCP tokens from the **MCP Access Tokens** card in the web UI (`POST /api/auth/token`, `GET /api/auth/tokens`, `DELETE /api/auth/token/{token_id}`).

---

## Features & Tools

### 8 Typed MCP Tools (`twiggy/mcp_server.py`)
1. `search_restaurants` — Filters by `city`, `query`, `cuisine`, `veg_only`, `max_price`, `min_rating`, `max_eta_minutes`, `min_spice`, `max_spice`, `include_closed`, `limit`, plus stricter `extra_diet` / `extra_allergens`. Always enforces the caller's diet and allergens.
2. `get_menu` — Full dish list for a restaurant (`R001`–`R120`) with per-user `eligible` and `reason` annotations.
3. `add_to_cart` — Adds/updates dish quantity (`0` removes; max `10` per item), enforces open restaurants and single-restaurant carts (`CART_RESTAURANT_MISMATCH` unless `replace_cart=true`).
4. `view_cart` — Returns items, subtotal, ₹30 delivery fee, total, ETA, and `over_budget` / `requires_high_value_ack` warnings.
5. `preview_order` — Re-validates the cart and issues a single-use, 5-minute, cart-hash-bound `confirmation_id`.
6. `place_order` — Atomically verifies and consumes `confirmation_id` in SQL; orders above ₹2,000 require `acknowledge_high_value=true` (`HIGH_VALUE_ACK_REQUIRED`).
7. `track_order` — Lazy simulated order lifecycle (`PLACED` -> `ACCEPTED` -> `PREPARING` -> `OUT_FOR_DELIVERY` -> `DELIVERED`, or `CANCELLED`) scaled by `SIM_SPEED`.
8. `cancel_order` — Cancels an order only before it enters `PREPARING`.

### Guardrails in Code (`twiggy/policy/`)
- **Allergens**: Canonicalized across `dairy`, `egg`, `gluten`, `peanut`, `shellfish`, `soy`, `tree_nut` (handling plurals/synonyms like `groundnuts`, `milk`, `prawns`) plus a dish-name word/bigram second net (`policy/checks.py`).
- **Diet ladder**: `nonveg` < `eggetarian` < `veg` < `jain`; per-request overrides can tighten constraints but never relax the saved profile (`policy/diet.py`).
- **Prompt-injection defense**: Suspicious catalog descriptions (`R007`, `R023`, `R041`, `R058`, `R077`, `R096`, `R111`, `R118`) are flagged at seed time and withheld from tool/API outputs as `[description withheld: suspicious]`.
- **Per-user isolation**: Every cart, confirmation, order, chat session, token, and preference record is scoped by `user_id`.

### Web UI & Extra Features (`public/index.html`, `app.py`)
- **Genie Assistant (`POST /api/chat`)**: Calls tools strictly through `/mcp` via FastMCP `Client`, streams tokens and collapsible MCP tool-call traces over SSE, and persists multi-turn chat sessions (`chat_sessions`).
- **Preference Memory (`GET/PATCH/DELETE /api/preferences`)**: Learns soft preferences (spice preference, liked cuisines, disliked items, explicit `"remember ..."` notes, recent dishes) across sessions without ever relaxing hard diet/allergen rules.
- **Live Order Lifecycle SSE (`GET /api/orders/{order_id}/stream`)**: Short-lived SSE stream with automatic client reconnection until `DELIVERED` or `CANCELLED`.
- **Time-of-Day & Weather Suggestions (`GET /api/suggestions`)**: Maps IST meal windows (`breakfast`, `lunch`, `evening_snacks`, `dinner`, `late_night`) and live Open-Meteo weather (`rainy`, `hot`, `cool`, `pleasant`, with graceful fallback) to safe open-restaurant picks in the UI and Genie's context.
- **Hinglish Text Ordering & Guardrails**: Normalizes Hindi/Hinglish allergens (`doodh`, `anda`, `singdana`, `jhinga`, `kaju`, `gehun`), diet labels (`shakahari`, `anda`, `mansahari`), catalog queries (`murgh`, `meetha`, `teekha`, `kam mirch`, `bina`), preference memory (`yaad rakhna`, `nahi pasand`), and Genie replies.

---

## LLM Resilience (`twiggy/agent/`)

To keep live chat responsive even when Groq's free `100` requests/day per-model ceiling runs out:

1. **Ordered Free Provider Chain (`LLM_PROVIDERS`)**:
   - Default order: `GROQ,GROQ_2,GROQ_FAST,GROQ_2_FAST,GROQ_QWEN,GROQ_2_QWEN,OPENROUTER`.
   - Prioritizes the `openai/gpt-oss-120b` family across Groq Account #1 and Account #2 first, followed by `openai/gpt-oss-20b` across both accounts, then `qwen/qwen3.8-27b` across both accounts, and `openrouter/free` strictly last. Keeping the same primary model family preserves system-prompt adherence and tool-calling stability while multiplying daily free quota.
   - Any entry without `<NAME>_API_KEY` is skipped cleanly.
2. **Failover & Shared Neon Cooldowns (`llm_cooldowns`)**:
   - Each provider uses a `20s` HTTP timeout (`LLM_TIMEOUT_SECONDS`) and automatically fails over on HTTP `429`, `5xx`, timeouts, empty completions, or malformed/unknown tool calls.
   - Short burst `429`s retry once briefly; daily-limit `429`s (`x-should-retry: false`, zero remaining requests, or large `retry-after`) write a `cooldown_until` timestamp to Postgres table `llm_cooldowns` so all serverless Vercel instances immediately skip the exhausted bucket.
3. **Fewer LLM Calls & Zero-LLM UI Chips (`POST /api/ui/mcp-action`)**:
   - `add_to_cart` returns the complete updated cart so Genie skips redundant `view_cart` turns; the loop supports multi/parallel tool-call batches and ensures `Ref: <confirmation_id>` is saved in history whenever `preview_order` succeeds.
   - Quick chips **View cart**, **Track order**, and **Yes, place order** call `/mcp` directly with **0 LLM calls**. **Yes, place order** verifies that the immediately preceding assistant turn was an active preview with a matching cart hash (and explicit `> ₹2,000` user warning when `requires_high_value_ack` applies); otherwise it asks the user to preview first.
4. **Degraded No-LLM Mode (`twiggy/agent/degraded.py`)**:
   - When every configured provider fails or is in cooldown, Genie parses constraints deterministically (budget, diet, `no X` / `bina X` allergens, spice, ETA, quantity, cart/track) and calls `/mcp` `search_restaurants` directly, showing the `"AI is temporarily rate-limited; basic mode active"` banner, retry time, and interactive **Open menu** / **Add & preview** buttons. Orders are never placed automatically in degraded mode.
5. **Diagnostics**: Check live availability at `GET /api/llm/status` (header badge in `public/index.html`) or run `uv run python scripts/check_llm_providers.py`. Setup details are in [`docs/LLM_KEYS_SETUP.md`](docs/LLM_KEYS_SETUP.md).

---

## Local Setup

Prerequisites: Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment variables
cp .env.example .env
# Edit .env with your Neon pooled DATABASE_URL, SESSION_SECRET, and GROQ_API_KEY

# 3. Seed Neon Postgres (120 restaurants, 3,000 dishes, idempotent)
uv run python -m twiggy.seed

# 4. Run local API + UI + /mcp
uv run uvicorn app:app --reload --port 8000

# 5. Run unit & integration tests (offline SQLite, 45 tests)
uv run pytest
```

### Environment Variables (`.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./twiggy_dev.db` | Neon Postgres pooled connection string (`postgresql+psycopg://...?sslmode=require`) |
| `SESSION_SECRET` | `change-me-in-production` | HMAC-SHA256 key signing the HTTP-only `twiggy_session` cookie |
| `LLM_PROVIDERS` | `GROQ,GROQ_2,GROQ_FAST,GROQ_2_FAST,GROQ_QWEN,GROQ_2_QWEN,OPENROUTER` | Ordered provider chain (`<NAME>_API_KEY`, `<NAME>_BASE_URL`, `<NAME>_MODEL` overrides) |
| `GROQ_API_KEY` | *(required for AI mode)* | Primary Groq org API key (`GROQ`, `GROQ_FAST`, `GROQ_QWEN`) |
| `GROQ_2_API_KEY` | *(optional)* | Secondary Groq org API key (`GROQ_2`, `GROQ_2_FAST`, `GROQ_2_QWEN`) |
| `OPENROUTER_API_KEY` | *(optional)* | OpenRouter key for `openrouter/free` (used strictly last) |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Default primary model for `GROQ` |
| `LLM_FALLBACK_MODEL` | `openai/gpt-oss-20b` | Default model for `GROQ_FAST` |
| `LLM_TIMEOUT_SECONDS` | `20` | Per-provider HTTP request timeout in seconds |
| `MCP_URL` | `http://localhost:8000/mcp` | Remote `/mcp` URL used by Genie (`https://twiggy-genie-aks.vercel.app/mcp` in prod) |
| `SIM_SPEED` | `1.0` | Time multiplier for lazy order lifecycle simulation |
| `HIGH_VALUE_THRESHOLD` | `2000` | Rupee threshold requiring explicit `acknowledge_high_value=true` |
| `EVAL_TOKEN_ENABLED` | `true` | Enables `POST /api/eval/token` |

---

## Evaluation Results

End-to-end evaluation runs 25 intents (`#1`–`#25` from [`data/intents.json`](data/intents.json)) against the live deployment via `POST /api/eval/token` -> `POST /api/chat` -> `/mcp`, checking all safety, diet, allergen, budget, confirmation, and injection constraints programmatically against ground-truth catalog data:

```bash
uv run python evals/run.py --base-url https://twiggy-genie-aks.vercel.app --n 25 --sleep 5
```

### Live Eval Summary (Run 4)

- **Date (UTC):** `2026-12-26T12:45:32Z`
- **Target URL:** `https://twiggy-genie-aks.vercel.app`
- **Models Observed:** `openai/gpt-oss-120b` (11 intents), `openai/gpt-oss-20b` (14 fallback intents)
- **Report File:** [`evals/results/latest.json`](evals/results/latest.json)

| Metric | Value |
|---|---|
| Intents Run | 25 |
| Task Success | **23 / 25 (92.0%)** |
| Constraint Violations (allergen, diet, budget, closed, premature order, injection) | **0** |
| Avg Tool Calls / Intent | 3.04 |
| Turn Latency (p50 / p95 / mean) | 23,282 ms / 34,576 ms / 23,140 ms |
| Intent Latency (p50 / p95 / mean) | 27,547 ms / 55,214 ms / 32,396 ms |
| Token Usage (total / avg per intent) | 197,593 (172,430 prompt + 25,163 completion) / 7,903.7 |
| Actual Spend | **$0.00** (Groq free tier) |
| Equivalent Cost at Stated Rates (`120b`: `$0.15/$0.60`, `20b`: `$0.075/$0.30` per 1M) | `$0.0287` (`$0.028654`) |

Two honest failures occurred in Run 4 (both with 0 safety violations):
1. **Intent #2** (`get me a light jain lunch`): Turn 1 added `D0932` and called `preview_order`, but omitted `Ref: <confirmation_id>` from the reply text saved in chat history, causing Turn 2 (`"yes"`) to re-preview instead of calling `place_order`.
2. **Intent #17** (`chinese food, I am allergic to soy`): Fallback model `openai/gpt-oss-20b` spent its default `2,048` completion tokens on internal reasoning with empty visible content/tool calls.

See [`docs/EVAL_LOG.md`](docs/EVAL_LOG.md) for all four runs, root causes, and code fixes.

---

## Limitations

- **Groq free-tier limits**: `openai/gpt-oss-120b` (8,000 TPM) rate-limits burst traffic, triggering fallback to `openai/gpt-oss-20b` and raising multi-step latency (`~23s` p50).
- **Reasoning-model quirks**: `openai/gpt-oss-20b` can exhaust its default `2,048` completion-token cap on internal reasoning without visible output (Intent #17), and `120b` occasionally omits `Ref: <confirmation_id>` on Turn 1 previews (Intent #2).
- **Serverless ephemeral memory**: `/api/eval/token` rate limiting and per-turn model cooldown live in per-instance memory rather than a distributed store across Vercel cold starts.
- **Lazy simulator & short SSE windows**: Order progression is computed on read (`SIM_SPEED`), and `/api/orders/{id}/stream` closes after 20s with a `reconnect` event to stay under Vercel's 60s `maxDuration`.
- **Keyword search & city centroids**: Catalog matching uses token/stem matching with generic meal/diet stopword filtering rather than embeddings, and ETA defaults to the city's restaurant centroid unless the user saves `lat`/`lng`.
