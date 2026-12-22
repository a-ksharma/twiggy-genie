---
description: Day-by-day build plan for Twiggy Genie (Dec 21-27)
---
1. Day 1: uv project, FastAPI skeleton + /health + static page, Neon DB, SQLAlchemy models, seed script (ids unchanged, injections flagged), auth + profile, FastMCP mounted at /mcp with a dummy tool + bearer verifier, DEPLOY to Vercel and confirm /health, /mcp and the DB work live.
2. Day 2: catalog search filters, menus, cart, ETA, orders, lazy simulator, closed rules, /api/eval/token, unit tests.
3. Day 3: all 8 MCP tools with Pydantic schemas, preview/place confirmation flow, policy layer + guardrail tests. Verify with MCP Inspector on the LIVE URL.
4. Day 4: Genie: Groq client, MCP client, tool loop, SSE chat, UI (trace + cart panel), multi-turn, ask-vs-act, confirmation.
5. Day 5: evals harness + real results, fix failures, SSE order tracking, preference memory (G2).
6. Day 6: README, ARCHITECTURE.md, EVAL_LOG, final live check with a fresh token, submit before 11:59 PM IST.
Commit, push and re-check the live URL after every step.
