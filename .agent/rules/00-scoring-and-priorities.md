---
trigger: always_on
---
# Scoring-driven priorities

Points: Auth/data 10 | Commerce API 15 | MCP server 20 | Agent 20 | Guardrails 15 | Evals 10 | Engineering 10 | Bonus +30.
Hidden tests: graders connect to OUR deployed /mcp and run 15 ordering tasks (allergen traps, diet traps, budget traps, injected restaurant descriptions). They may drive the tools with their own agent, so the MCP SERVER ITSELF must enforce every guardrail — never rely on Genie.

Walkthrough questions we must answer from the code:
1. Why does the confirmation id live in code?
2. How does the agent decide to ask vs act?
3. One eval failure and what was changed (keep a real log in docs/EVAL_LOG.md).

Order of work: skeleton + deploy -> schema + seed -> commerce services -> /api/eval/token + MCP tools -> guardrails + tests -> Genie -> evals -> README/ARCHITECTURE -> bonus.
No bonus features until M1-M6 are green on the LIVE URL. Honest eval numbers beat flattering ones.
