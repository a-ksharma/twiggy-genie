"""Diagnostic script to probe every configured LLM provider with a 1-token request.

How this works / why:
- Loads the ordered provider chain (`LLM_PROVIDERS`) via `resolve_llm_providers`.
- Sends a minimal 1-token request (`max_tokens=5`, `timeout=20s`) directly over
  HTTPS so raw `retry-after` and `x-ratelimit-*` headers are visible on both
  `200 OK` and `429` responses.
- Never prints API keys or `Authorization` headers; safe to copy-paste in logs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import httpx2

# Ensure `twiggy` imports resolve when executed directly (`python scripts/check_llm_providers.py`).
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from twiggy.agent.llm import resolve_llm_providers  # noqa: E402

_HEADER_KEYS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "retry-after",
    "x-should-retry",
)


def probe_provider(
    *,
    name: str,
    api_key: str,
    base_url: str,
    model: str,
    timeout: float = 20.0,
) -> dict[str, str | int | bool]:
    """Send a 1-token completion request and collect status + rate-limit headers."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in base_url.lower():
        headers["HTTP-Referer"] = "https://twiggy-genie-aks.vercel.app"
        headers["X-Title"] = "Twiggy Genie"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 5,
        "temperature": 0,
    }

    started = time.perf_counter()
    try:
        with httpx2.Client(timeout=timeout) as client:
            resp = client.post(endpoint, headers=headers, json=payload)
        latency_ms = max(1, int((time.perf_counter() - started) * 1000))
        rl_headers = {
            k: resp.headers[k]
            for k in _HEADER_KEYS
            if k in resp.headers and resp.headers[k]
        }
        return {
            "name": name,
            "model": model,
            "ok": resp.status_code == 200,
            "status_code": resp.status_code,
            "latency_ms": latency_ms,
            "headers": ", ".join(f"{k}={v}" for k, v in rl_headers.items()) or "none",
            "detail": "" if resp.status_code == 200 else resp.text[:140].replace("\n", " "),
        }
    except Exception as exc:
        latency_ms = max(1, int((time.perf_counter() - started) * 1000))
        return {
            "name": name,
            "model": model,
            "ok": False,
            "status_code": 0,
            "latency_ms": latency_ms,
            "headers": "none",
            "detail": type(exc).__name__,
        }


def main() -> int:
    """Probe configured LLM providers and print a clean status table."""
    parser = argparse.ArgumentParser(description="Check configured free LLM providers.")
    parser.add_argument("--timeout", type=float, default=20.0, help="Per-provider timeout (s)")
    args = parser.parse_args()

    providers = resolve_llm_providers(include_unconfigured=True)
    if not providers:
        print("No providers listed in LLM_PROVIDERS.")
        return 1

    print(f"Probing {len(providers)} provider entries (timeout={args.timeout:.0f}s):\n")
    ok_count = 0
    configured_count = 0

    for prov in providers:
        if not prov.api_key:
            print(f"[SKIP] {prov.name:<12} | model={prov.model:<22} | key missing ({prov.name}_API_KEY)")
            continue
        configured_count += 1
        res = probe_provider(
            name=prov.name,
            api_key=prov.api_key,
            base_url=prov.base_url,
            model=prov.model,
            timeout=args.timeout,
        )
        tag = "OK  " if res["ok"] else "FAIL"
        if res["ok"]:
            ok_count += 1
        print(
            f"[{tag}] {prov.name:<12} | model={prov.model:<22} | http={res['status_code']:<3} | "
            f"{res['latency_ms']:>4}ms | headers: {res['headers']}"
        )
        if res["detail"]:
            print(f"       detail: {res['detail']}")

    print(f"\nSummary: {ok_count}/{configured_count} configured providers responded HTTP 200.")
    return 0 if ok_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
