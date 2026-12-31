"""Configuration schema for context selector."""

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)

# Settings that never did anything and are gone. From 0.35 to 0.39, gptme's first start wrote
# them into the user's config with these values.
_REMOVED_DEFAULTS = {
    "cost_limit_daily": 0.3,
    "file_mention_weight": 2.0,
    "file_recency_weight": 1.0,
}


@dataclass
class ContextSelectorConfig:
    """Configuration for context selection behavior.

    This configuration controls which selection strategy is used,
    request limits, and strategy-specific parameters.
    """

    enabled: bool = True
    strategy: Literal["rule", "llm", "hybrid"] = "hybrid"
    llm_model: str = "openai/gpt-6-luna"
    max_candidates: int = 20  # Pre-filter size for hybrid
    max_selected: int = 5  # Final selection size
    max_tokens: int | None = (
        # Output cap for the selection call. The answer is short, but a reasoning
        # model's thinking counts too: with too little room it returns nothing.
        2048
    )

    # Strict API request bounds are opt-in and must be configured together.
    max_input_bytes: int | None = None
    max_provider_requests: int | None = None

    # Lesson-specific configuration
    lesson_use_yaml_metadata: bool = True
    lesson_priority_boost: dict[str, float] = field(
        default_factory=lambda: {"high": 2.0, "critical": 3.0}
    )

    def __post_init__(self) -> None:
        """Reject values that would bypass a cap or crash at selection time.

        Errors start with the dotted TOML key so config loaders can name it.
        """

        def fail(key: str, expected: str) -> None:
            raise ValueError(
                f"context.selector.{key} must be {expected}, got {getattr(self, key)!r}"
            )

        # A quoted "false" is a non-empty string, so it would read as true.
        for key in ("enabled", "lesson_use_yaml_metadata"):
            if not isinstance(getattr(self, key), bool):
                fail(key, "true or false")
        if self.strategy not in ("rule", "llm", "hybrid"):
            fail("strategy", '"rule", "llm" or "hybrid"')
        if not isinstance(self.llm_model, str):
            fail("llm_model", "a string")
        # A negative cap is a negative slice, which keeps nearly everything.
        for key in ("max_candidates", "max_selected"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                fail(key, "a non-negative integer")
        for key in ("max_tokens", "max_input_bytes", "max_provider_requests"):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value <= 0):
                fail(key, "a positive integer")
        boost = self.lesson_priority_boost
        if not isinstance(boost, dict) or not all(
            type(value) in (int, float) for value in boost.values()
        ):
            fail("lesson_priority_boost", "a table of numbers")
        # Half-configured bounds would fail every LLM call, and HybridSelector
        # swallows that ValueError, so reject them here.
        # Lead with the configured key so the loader can locate its source file.
        if self.max_input_bytes is not None and self.max_provider_requests is None:
            raise ValueError(
                "context.selector.max_input_bytes requires max_provider_requests"
            )
        if self.max_provider_requests is not None and self.max_input_bytes is None:
            raise ValueError(
                "context.selector.max_provider_requests requires max_input_bytes"
            )
        if self.max_input_bytes is not None and self.max_tokens is None:
            fail("max_tokens", "set when request bounds are configured")

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "ContextSelectorConfig":
        """Create config from dictionary (typically from gptme.toml)."""
        if not isinstance(config_dict, dict):
            raise ValueError(
                'context.selector must be a table, e.g. [context.selector] with strategy = "hybrid"'
            )
        known = {k: v for k, v in config_dict.items() if k in cls.__dataclass_fields__}
        # Only a value of the user's own is worth a warning, not one gptme wrote itself.
        if unknown := sorted(
            key
            for key in config_dict.keys() - known.keys()
            if key not in _REMOVED_DEFAULTS
            or config_dict[key] != _REMOVED_DEFAULTS[key]
        ):
            logger.warning(f"Unknown keys in context.selector: {unknown} (ignored)")
        return cls(**known)
