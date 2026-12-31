"""Composer effort capabilities. Unknown models inherit rather than guessing."""

from .types import ModelMeta

# Moonshot's K3 models always reason and need their reasoning sent back on
# every turn. Which effort levels they take depends on the model.
# https://platform.kimi.ai/docs/api/models-overview
# Matched by prefix, so that K3 models without an entry in data.py count too.
_KIMI_K3_PREFIX = "kimi-k3"


def is_kimi_k3(model: ModelMeta) -> bool:
    """Whether this is a K3 model on Moonshot's own API."""
    return model.provider == "moonshot" and model.model.startswith(_KIMI_K3_PREFIX)


def kimi_k3_effort_levels(model: ModelMeta) -> list[str]:
    """Effort levels of a K3 model; unknown ones get those all K3 models take."""
    if model.model.startswith("kimi-k3.2-flash"):
        return ["low", "medium", "high", "xhigh", "max"]
    return ["low", "high", "max"]


def reasoning_effort_levels(model: ModelMeta) -> list[str]:
    """Return only levels the selected model/transport can represent."""
    name = model.model.split("@", 1)[0].split(":", 1)[0]
    provider = model.provider
    if not model.supports_reasoning:
        return []
    if is_kimi_k3(model):
        return kimi_k3_effort_levels(model)
    if provider == "anthropic":
        # https://platform.claude.com/docs/en/build-with-claude/effort
        # "opus-5" and "sonnet-5" cover 5, 5.5 and 5.6.
        if (
            "opus-4-7" in name
            or "opus-4-8" in name
            or "opus-5" in name
            or "sonnet-5" in name
            or "haiku-5-5" in name
            or "fable-5" in name
        ):
            return ["low", "medium", "high", "xhigh", "max"]
        if "opus-4-6" in name or "sonnet-4-6" in name:
            return ["low", "medium", "high", "max"]
        return ["low", "medium", "high"]
    if provider == "openrouter":
        # OpenRouter translates these common levels to upstream budgets. Do not
        # advertise disable/minimal/max for arbitrary always-thinking models.
        if name == "minimax/minimax-m3.1-flash":
            return ["low", "medium", "high", "xhigh", "max"]
        return ["low", "medium", "high"]
    if provider in ("openai", "openai-subscription"):
        if "pro" in name:
            # Pro tiers have a different compute contract; inherit until their
            # per-model supported levels are explicitly catalogued.
            return []
        if name.startswith(("o1", "o3", "o4")):
            return ["low", "medium", "high"]
        if name.startswith(("gpt-5", "gpt-6")):
            levels = ["low", "medium", "high"]
            if name.startswith(
                (
                    "gpt-5.1",
                    "gpt-5.2",
                    "gpt-5.3",
                    "gpt-5.4",
                    "gpt-5.5",
                    "gpt-5.6",
                    "gpt-6",
                )
            ):
                if provider == "openai":
                    levels.insert(0, "none")
                if not name.startswith("gpt-5.1"):
                    levels.append("xhigh")
            elif provider == "openai":
                levels.insert(0, "minimal")
            return levels
    return []


def validate_reasoning_effort(model: ModelMeta, effort: str | None) -> None:
    """Reject incompatible explicit selections before dispatching a generation."""
    if effort and effort not in reasoning_effort_levels(model):
        raise ValueError(
            f"Reasoning effort {effort!r} is not supported for {model.full}; "
            "select Default to inherit or choose a supported level."
        )
