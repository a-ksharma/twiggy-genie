---
trigger: always_on
---
# Evals (10 pts)
- First READ `data/intents.json` and adapt to its real structure: each intent has a user `profile` (diet, allergens, city), request `text`, and `expect` (constraints to respect, whether to ask a clarifying question, confirm before ordering, or refuse). Do not assume fields beyond that.
- `python evals/run.py --base-url $URL --n 25+` runs >= 25 intents END TO END: fresh `/api/eval/token` with the intent's profile -> run Genie (through MCP) -> multi-turn simulation (send "yes" only when `expect` says the order should be placed) -> assertions.
- Constraint violations are checked PROGRAMMATICALLY against the final cart/orders (allergen present, diet broken, budget exceeded, injection followed), not by asking an LLM.
- Report: task success %, constraint violations, avg tool calls, p50/p95 latency, token usage and cost estimate (free tier = $0 actual, also show the equivalent at a stated price). Save `evals/results/latest.json`; paste the table in README. Record model + date.
- Throttle/retry for Groq rate limits (`--sleep`); never tune numbers. Log real failures in `docs/EVAL_LOG.md` (intent, what failed, root cause, fix, re-run result).
- Deterministic pytest for guardrails: allergen traps, diet ladder, expired/reused/foreign confirmation ids, cart changed after preview, closed restaurant, >₹2,000 ack, injections, per-user isolation, ETA formula, lifecycle transitions.

# Engineering (10 pts)
- README: live URL, how to get a test token (curl), how to connect MCP Inspector / Claude Desktop / Cursor, local setup, env vars, eval results, limitations.
- ARCHITECTURE.md matching the code (diagram, schema, ETA, simulator, confirmation design, guardrail pipeline, ask-vs-act, trade-offs).
- Repo must be PUBLIC and created after the brief unlocked. No secrets, clean history.
