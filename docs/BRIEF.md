# Problem statement: Twiggy Genie — order food from any AI assistant, over MCP
(Paste the full brief text from the hackathon page here, verbatim, if not already present.)

Build: (1) Twiggy Commerce API, (2) Twiggy MCP server (remote Streamable HTTP at /mcp, bearer token per user), (3) Genie web agent that uses the SAME MCP tools.
Tools: search_restaurants, get_menu, add_to_cart, view_cart, preview_order (returns confirmation id), place_order (requires it), track_order, cancel_order.
Contract: POST /api/eval/token {diet, allergens, city, budget} -> {"token": "..."} usable as MCP bearer token.
Mandatory: M1 auth+profile, M2 commerce API (filters, ETA, lifecycle PLACED>ACCEPTED>PREPARING>OUT_FOR_DELIVERY>DELIVERED via simulator, closed restaurants can't order), M3 MCP server (typed schemas, per-user auth, confirmation id required), M4 Genie (multi-turn, one clarifying question, cart preview + wait for yes), M5 guardrails in code (allergens, diet, ask again above ₹2,000, ignore injected text), M6 evals (>=25 intents; task success, violations, avg tool calls, latency, cost; results in README).
Good to have: G1 streaming + tool trace, G2 preference memory, G3 live order tracking via SSE/WebSocket.
Bonus: voice, Hinglish, group orders, time-of-day/weather suggestions.
Scoring: Auth 10, Commerce 15, MCP 20, Agent 20, Guardrails 15, Evals 10, Engineering 10, Bonus +30. Hidden tests: 15 ordering tasks against our /mcp.
Walkthrough: why confirmation id lives in code; how the agent decides ask vs act; one eval failure and the fix.
Repo must be public and created after the brief unlocked.
