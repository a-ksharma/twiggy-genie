# Free LLM Provider Keys & Vercel Setup Guide

Twiggy Genie rotates across free OpenAI-compatible providers in strict order (`LLM_PROVIDERS`), skipping any entry whose API key is empty and always keeping OpenRouter strictly last:

```text
GROQ (openai/gpt-oss-120b, key #1)
  -> GROQ_2 (openai/gpt-oss-120b, key #2)
  -> GROQ_FAST (openai/gpt-oss-20b, key #1)
  -> GROQ_2_FAST (openai/gpt-oss-20b, key #2)
  -> GROQ_QWEN (qwen/qwen3.8-27b, key #1)
  -> GROQ_2_QWEN (qwen/qwen3.8-27b, key #2)
  -> OPENROUTER (openrouter/free, last resort)
```

> **Note:** Each Groq organization gets **100 requests/day (`8,000` TPM) per model**. Adding a second Groq organization (`GROQ_2_API_KEY`) doubles daily capacity across all three Groq models (`600` RPD combined before hitting OpenRouter). If a key is omitted, that provider is skipped automatically.

---

## 1. Groq Account #1 (`GROQ_API_KEY`)

1. Sign up / log in at **https://console.groq.com**
2. Go to **API Keys** -> **Create API Key** -> copy the `gsk_...` secret.
3. Set environment variable:
   - `GROQ_API_KEY=gsk_...`
   - Automatically powers `GROQ` (`openai/gpt-oss-120b`), `GROQ_FAST` (`openai/gpt-oss-20b`), and `GROQ_QWEN` (`qwen/qwen3.8-27b`) unless overridden with `<NAME>_API_KEY`.
4. Check live limits & quota in Groq Console: **Settings -> Limits** (**https://console.groq.com/settings/limits**).

---

## 2. Groq Account #2 (`GROQ_2_API_KEY`)

1. Create a **second** Groq account using a different email address (so it has a separate Groq Organization ID; keys inside the same org share the `100` RPD/model quota) at **https://console.groq.com**.
2. Go to **API Keys** -> **Create API Key** -> copy the second `gsk_...` key.
3. Set environment variable:
   - `GROQ_2_API_KEY=gsk_...`
   - Automatically powers `GROQ_2` (`openai/gpt-oss-120b`), `GROQ_2_FAST` (`openai/gpt-oss-20b`), and `GROQ_2_QWEN` (`qwen/qwen3.8-27b`).
4. Check limits in the second account at **https://console.groq.com/settings/limits**.

---

## 3. OpenRouter Free Fallback (`OPENROUTER_API_KEY`)

1. Sign up / log in at **https://openrouter.ai**
2. Go to **Settings -> Keys** (**https://openrouter.ai/settings/keys**) -> **Create Key** -> set optional spend limit to `$0` -> copy `sk-or-v1-...`.
3. Set environment variable:
   - `OPENROUTER_API_KEY=sk-or-v1-...`
   - Uses `openrouter/free` (free router across active zero-cost tool-calling models) strictly **last** in `LLM_PROVIDERS`.
4. Check free-tier limits & activity at **https://openrouter.ai/activity** and **https://openrouter.ai/docs/api/reference/limits** (`20` RPM, `50` RPD on `< $10` credit accounts or `1,000` RPD with `>= $10` lifetime top-up, `$0` charge on `:free` / `openrouter/free`).
5. Recommended privacy check on OpenRouter: **Settings -> Privacy** -> keep provider data retention settings aligned with your preferences (Twiggy never sends raw tokens or DB secrets in prompts).

---

## 4. Add Variables to Vercel & Redeploy

### Option A: Vercel Dashboard
1. Open your **twiggy-genie** project in Vercel -> **Settings** -> **Environment Variables**.
2. Add each secret with Environment set to **Production** (and Preview if desired):
   - `GROQ_API_KEY`
   - `GROQ_2_API_KEY`
   - `OPENROUTER_API_KEY`
   - Optional overrides if you customize order/models:
     - `LLM_PROVIDERS` = `GROQ,GROQ_2,GROQ_FAST,GROQ_2_FAST,GROQ_QWEN,GROQ_2_QWEN,OPENROUTER`
     - `LLM_TIMEOUT_SECONDS` = `20`
     - `<NAME>_BASE_URL` / `<NAME>_MODEL` (optional overrides for any entry in `LLM_PROVIDERS`)
3. Open **Deployments** -> open the `...` menu on the latest Production deployment -> **Redeploy** (environment variable edits only apply to new deployments).

### Option B: Vercel CLI
```bash
vercel env add GROQ_API_KEY production
vercel env add GROQ_2_API_KEY production
vercel env add OPENROUTER_API_KEY production
vercel --prod
```

---

## 5. Verify Local & Live Providers

1. **Local probe** (sends a 1-token request to each configured provider and prints rate-limit headers):
   ```bash
   uv run python scripts/check_llm_providers.py
   ```
2. **Live deployment status** (verifies configured count and shared Neon `llm_cooldowns` with zero secret leakage):
   ```bash
   curl -sS https://twiggy-genie-aks.vercel.app/api/llm/status | python -m json.tool
   ```
3. In the web UI at https://twiggy-genie-aks.vercel.app, verify the header badge shows **AI Ready (X/Y)** (green) when any provider is available, or **Basic Mode** (amber) with clickable direct `/mcp` controls if all providers are cooling down.
