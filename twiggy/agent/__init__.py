"""Genie AI ordering agent package (Groq LLM client, MCP client, prompt, and loop).

How this works / why:
- Isolates all agent orchestration inside `twiggy/agent/` while keeping every
  commerce/guardrail call strictly behind the remote `/mcp` server via
  `TwiggyMCPClient` (never calling `twiggy/services/*` directly).
"""

from twiggy.agent.llm import (
    GroqLLMClient,
    ResilientLLMClient,
    TokenUsage,
    resolve_llm_providers,
)
from twiggy.agent.loop import run_genie_turn
from twiggy.agent.mcp_client import MCPToolCallResult, TwiggyMCPClient
from twiggy.agent.prompt import build_system_prompt

__all__ = [
    "GroqLLMClient",
    "MCPToolCallResult",
    "ResilientLLMClient",
    "TokenUsage",
    "TwiggyMCPClient",
    "build_system_prompt",
    "resolve_llm_providers",
    "run_genie_turn",
]
