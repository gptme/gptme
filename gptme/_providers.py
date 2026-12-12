"""Built-in provider names shared by config and inference without LLM imports."""

from typing import Literal, cast, get_args

# Built-in providers (static list)
BuiltinProvider = Literal[
    "opencode-go",
    "openai",
    "openai-subscription",
    "anthropic",
    "azure",
    "openrouter",
    "requesty",
    "gptme",
    "gemini",
    "groq",
    "xai",
    "grok-subscription",
    "deepseek",
    "moonshot",
    "nvidia",
    "local",
    "mock",
]
PROVIDERS: list[BuiltinProvider] = cast(
    list[BuiltinProvider], get_args(BuiltinProvider)
)
