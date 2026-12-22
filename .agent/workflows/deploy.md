---
description: Deploy and smoke-test on Vercel + Neon
---
1. `.env.example` lists: DATABASE_URL (Neon pooled), SESSION_SECRET, GROQ_API_KEY, LLM_MODEL, LLM_FALLBACK_MODEL, MCP_URL, SIM_SPEED, HIGH_VALUE_THRESHOLD, EVAL_TOKEN_ENABLED.
2. `uv run pytest`. 
3. `uv run python -m twiggy.seed` against Neon.
4. Push to GitHub; import the repo in Vercel; set env vars; deploy. Check function `maxDuration` in vercel.json.
5. Smoke test the LIVE URL:
   `curl -X POST $URL/api/eval/token -H 'content-type: application/json' -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'`
   then MCP Inspector: `npx @modelcontextprotocol/inspector --server-url $URL/mcp --transport http` with `Authorization: Bearer <token>`; call get_menu R001 and add_to_cart D0001.
6. Open the web UI, chat, watch tool trace + cart + order lifecycle.
7. Optional: free external pinger (cron-job.org / UptimeRobot) hitting /health every 5 min to reduce cold starts.
