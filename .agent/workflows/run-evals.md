---
description: Run evals and log failures honestly
---
1. `uv run python evals/run.py --base-url $URL --n 25 --sleep 2`
2. Read `evals/results/latest.json`; list failures and constraint violations.
3. For each: find root cause -> fix in code (never special-case intent text) -> add a regression test -> append to docs/EVAL_LOG.md.
4. Re-run; paste the summary table into README.
