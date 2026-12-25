"""Genie AI ordering agent package (Groq LLM client, MCP client, prompt, and loop).

How this works / why:
- Isolates all agent orchestration inside `twiggy/agent/` while keeping every
  commerce/guardrail call strictly behind the remote `/mcp` server via
  `TwiggyMCPClient` (never calling `twiggy/services/*` directly).
"""

from twiggy.agent.llm import GroqLLMClient, TokenUsage
from twiggy.agent.loop import run_genie_turn
from twiggy.agent.mcp_client import MCPToolCallResult, TwiggyMCPClient
from twiggy.agent.prompt import build_system_prompt

__all__ = [
    "GroqLLMClient",
    "MCPToolCallResult",
    "TokenUsage",
    "TwiggyMCPClient",
    "build_system_prompt",
    "run_genie_turn",
]
