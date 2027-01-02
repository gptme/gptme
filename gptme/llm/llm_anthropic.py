import json
import logging
import os
import re
import threading
import time  # noqa: F401 - retained for compatibility with deadline test hooks
import zlib
from bisect import bisect_right
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    ParamSpec,
    Protocol,
    TypedDict,
    TypeVar,
    cast,
)

from httpx2 import NetworkError, RemoteProtocolError, Timeout, TimeoutException
from pydantic import BaseModel  # fmt: skip

from ..message import Message, MessageMetadata, UsageData, msgs2dicts
from ..telemetry import record_llm_request
from ..tools.base import ToolSpec, find_json_end, toolcall_re, truncate_tool_description
from ..tools.native_names import canonical_tool_name, native_tool_name
from .constants import _MIN_RESPONSE_TOKENS, parse_api_timeout
from .models import ModelMeta, get_model
from .request_cancel import RequestAborted, owned_provider_client, request_aborted
from .request_limits import (
    bounded_attempts,
    bounded_client,
    cap_timeout,
    reserve_request,
)
from .retry_abort import backoff_wait, current_generation
from .retry_policy import (
    DEFAULT_BASE_DELAY,
    SDK_MAX_RETRIES,
    get_max_retries,
    outlasts_retries,
    retry_delay_for_error,
)
from .sent_keys import record_sent_key
from .subagent_deadline import (
    remaining_subagent_timeout as _remaining_subagent_timeout,
)
from .subagent_deadline import (
    set_subagent_request_deadline,  # noqa: F401 - compatibility re-export
    subagent_request_timeout,
)
from .utils import (
    apply_cache_control,
    encodable,
    extract_tool_uses_from_assistant_message,
    parameters2dict,
    process_image_file,
)

ENV_REASONING = "GPTME_REASONING"
ENV_REASONING_BUDGET = "GPTME_REASONING_BUDGET"
ENV_THINKING_EFFORT = "GPTME_THINKING_EFFORT"
ENV_FAST_MODE = "GPTME_ANTHROPIC_FAST_MODE"

# Named effort levels → budget_tokens fallback values.  When the installed
# anthropic SDK exposes ``output_config.effort`` (>= 0.77) these are only
# used as the ``budget_tokens`` guard for max_tokens clamping; the true
# effort semantics (including ``xhigh``/``max`` adaptive thinking) are passed
# via ``output_config``.  On older SDKs they serve as the sole signal.
_THINKING_EFFORT_BUDGETS: dict[str, int] = {
    "low": 2000,
    "medium": 8000,
    "high": 16000,
    "xhigh": 24000,
    "max": 32000,
}
_EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]


# Models that reject the legacy ``thinking: {type: "enabled", budget_tokens: N}``
# format with HTTP 400 and require ``thinking: {type: "adaptive"}`` + the
# ``output_config.effort`` parameter.  See
# https://platform.claude.com/docs/en/docs/build-with-claude/extended-thinking
# ("Manual extended thinking is no longer supported on Claude Opus 4.7 or
# later models and returns a 400 error.")
_ALWAYS_THINKING_MODELS: frozenset[str] = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
    }
)
# Models that think when ``thinking`` is left out, but accept
# ``{type: "disabled"}`` at ``high`` effort or below.
_THINKING_CAN_BE_DISABLED_MODELS: frozenset[str] = frozenset(
    {"claude-haiku-5-5", "claude-opus-5", "claude-sonnet-5"}
)
_ADAPTIVE_THINKING_MODELS: frozenset[str] = (
    _ALWAYS_THINKING_MODELS
    | _THINKING_CAN_BE_DISABLED_MODELS
    | frozenset({"claude-opus-4-7", "claude-opus-4-8", "claude-sonnet-5-5"})
)

if TYPE_CHECKING:
    # noreorder
    import anthropic.types  # fmt: skip
    from anthropic import Anthropic  # fmt: skip

# output_config.effort was added in anthropic SDK 0.77.  On older installs the
# effort levels still work via the budget_tokens shim above; xhigh/max are
# approximations until the user upgrades.  No SDK constraint bump required —
# the code degrades gracefully.
try:
    import anthropic.types as _anthropic_types
except ImportError:
    _HAS_OUTPUT_CONFIG = False
else:
    _HAS_OUTPUT_CONFIG = hasattr(_anthropic_types, "OutputConfigParam")

logger = logging.getLogger(__name__)

_anthropic: "Anthropic | None" = None
_is_proxy: bool = False


# Per-thread opt-out of the native web search tool, so a caller can offer no
# tools for one request without touching process-wide environment variables.
_native_web_search_off = threading.local()


@contextmanager
def native_web_search_disabled() -> Generator[None, None, None]:
    """Skip the native web search tool for requests made by this thread."""
    previous = getattr(_native_web_search_off, "value", False)
    _native_web_search_off.value = True
    try:
        yield
    finally:
        _native_web_search_off.value = previous


def _inject_schema_instruction(messages, schema_name):
    """Inject instruction to use schema tool in the last user message.

    Args:
        messages: List of message dicts
        schema_name: Name of the schema to use

    Returns:
        Modified messages list
    """
    if not messages:
        return messages

    # Find last user message
    last_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            last_user_idx = i
            break

    if last_user_idx is None:
        return messages

    # Inject instruction in the content
    instruction = f"\n\nIMPORTANT: Return your response using the `return_{schema_name.lower()}` tool to ensure proper formatting."

    last_msg = messages[last_user_idx]
    if isinstance(last_msg["content"], str):
        last_msg["content"] = last_msg["content"] + instruction
    elif isinstance(last_msg["content"], list):
        # If content is a list, append as text block
        last_msg["content"].append({"type": "text", "text": instruction})

    return messages


def _extract_schema_result(content_blocks):
    """Extract structured result from tool call response.

    Args:
        content_blocks: Response content blocks from Anthropic

    Returns:
        Extracted tool call result or None
    """
    for block in content_blocks:
        if block.type == "tool_use" and block.name.startswith("return_"):
            # Return the tool input as the structured result
            return block.input
    return None


class _UsageMetrics(Protocol):
    @property
    def input_tokens(self) -> int | None: ...

    @property
    def output_tokens(self) -> int | None: ...

    @property
    def cache_creation_input_tokens(self) -> int | None: ...

    @property
    def cache_read_input_tokens(self) -> int | None: ...


_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _merge_stream_usage(
    start: _UsageMetrics | None, delta: _UsageMetrics
) -> _UsageMetrics:
    """Combine ``message_start`` usage with the ``message_delta`` usage.

    Anthropic's ``message_delta`` usage is cumulative but may omit fields
    (typically it carries only ``output_tokens``); omitted fields keep the
    ``message_start`` value, as the Anthropic SDK's own stream accumulator does.
    """
    if start is None:
        return delta
    merged = {}
    for field in _USAGE_FIELDS:
        value = getattr(delta, field, None)
        merged[field] = value if value is not None else getattr(start, field, None)
    return cast(_UsageMetrics, SimpleNamespace(**merged))


# Stop reasons where the output ran out of room mid-reply. Everything up to the
# cut is usable; only a tool call still being written at the cut is not.
_TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})


def _is_complete_tool_json(streamed: str) -> bool:
    """Whether the streamed argument fragments form a complete JSON object.

    Anthropic stops a tool_use block even when the token cap cut it off
    mid-arguments, so only the fragments themselves show whether the call can
    run. An empty fragment string is the no-argument call, which is complete.
    """
    try:
        return isinstance(json.loads(streamed or "{}"), dict)
    except (json.JSONDecodeError, TypeError):
        return False


def _empty_stream_ends_turn(
    usage: _UsageMetrics,
    model: str,
    stop_reason: str | None,
    *,
    received_output: bool,
) -> bool:
    """Whether a stream without output is a valid end of turn, not an error.

    Asks recovery's own rules, so telemetry and the error the user sees agree.
    """
    from .recovery import EmptyStreamError, empty_reply_is_final  # fmt: skip

    metadata: MessageMetadata = {"model": model, "usage": {}}
    if usage.output_tokens is not None:
        metadata["usage"]["output_tokens"] = usage.output_tokens
    if stop_reason in _TRUNCATED_STOP_REASONS:
        metadata["incomplete"] = True
    return empty_reply_is_final(
        EmptyStreamError(model, metadata, received_output=received_output)
    )


def _record_usage(
    usage: _UsageMetrics, model: str, success: bool = True
) -> MessageMetadata | None:
    """Record usage metrics as telemetry and return MessageMetadata."""
    if not usage:
        return None

    # Extract token counts
    input_tokens = usage.input_tokens
    output_tokens = usage.output_tokens
    cache_creation_tokens = usage.cache_creation_input_tokens
    cache_read_tokens = usage.cache_read_input_tokens

    # Calculate total tokens
    total_tokens = 0
    total_tokens += input_tokens or 0
    total_tokens += output_tokens or 0
    total_tokens += cache_creation_tokens or 0
    total_tokens += cache_read_tokens or 0

    # Record the LLM request with token usage
    record_llm_request(
        provider="anthropic",
        model=model,
        success=success,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_tokens=cache_creation_tokens,
        cache_read_tokens=cache_read_tokens,
        total_tokens=total_tokens if total_tokens > 0 else None,
    )

    # Calculate cost for metadata
    from ..telemetry import _calculate_llm_cost

    cost = _calculate_llm_cost(
        provider="anthropic",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_tokens=cache_creation_tokens,
        cache_read_tokens=cache_read_tokens,
    )

    # Build nested usage data
    usage_data: UsageData = {}
    if input_tokens is not None:
        usage_data["input_tokens"] = input_tokens
    if output_tokens is not None:
        usage_data["output_tokens"] = output_tokens
    if cache_read_tokens is not None:
        usage_data["cache_read_tokens"] = cache_read_tokens
    if cache_creation_tokens is not None:
        usage_data["cache_creation_tokens"] = cache_creation_tokens

    # Return MessageMetadata for attachment to Message
    metadata: MessageMetadata = {"model": model}
    if usage_data:
        metadata["usage"] = usage_data
    if cost > 0:
        metadata["cost"] = cost
    return metadata


def _resolve_thinking_budget() -> int:
    """Resolve thinking budget from ``GPTME_THINKING_EFFORT`` or ``GPTME_REASONING_BUDGET``.

    Precedence: if ``GPTME_THINKING_EFFORT`` is set, its level maps to a
    budget via ``_THINKING_EFFORT_BUDGETS``. Otherwise,
    ``GPTME_REASONING_BUDGET`` is parsed as an integer (default 16000).

    If both are set, ``GPTME_THINKING_EFFORT`` wins and a warning is logged.

    Reads via ``get_config().get_env()`` (not ``os.environ`` directly) so a
    subagent's thread-local config override (see ``subagent(reasoning_effort=...)``)
    takes effect without touching the parent process's or any sibling's setting.
    """
    from ..config import get_config  # fmt: skip

    config = get_config()
    effort = config.get_env(ENV_THINKING_EFFORT)
    budget_raw = config.get_env(ENV_REASONING_BUDGET)

    if effort is not None:
        level = _normalize_effort_level(effort)
        if budget_raw is not None:
            logger.warning(
                "Both %s and %s set; using %s=%s",
                ENV_THINKING_EFFORT,
                ENV_REASONING_BUDGET,
                ENV_THINKING_EFFORT,
                level,
            )
        return _THINKING_EFFORT_BUDGETS[level]

    if budget_raw is None:
        return _THINKING_EFFORT_BUDGETS["high"]
    try:
        return int(budget_raw)
    except ValueError as parse_err:
        raise ValueError(
            f"Invalid {ENV_REASONING_BUDGET} value: {budget_raw!r}. "
            "Must be a valid integer."
        ) from parse_err


def _fast_mode_kwargs() -> dict:
    """Return ``extra_body`` kwargs enabling Anthropic fast mode, or ``{}``.

    Fast mode (Claude Opus 4.8+ research preview) trades premium pricing for up
    to ~2.5x higher output tokens/sec via the ``speed: "fast"`` request field.
    It is sent through ``extra_body`` because the pinned anthropic SDK (^0.47)
    does not type the field natively; ``extra_body`` is merged verbatim into the
    request JSON, so this works regardless of SDK version.

    Opt-in via ``GPTME_ANTHROPIC_FAST_MODE=1`` (default off). When disabled this
    returns ``{}`` and has zero effect on the request — standard tier, standard
    pricing. When enabled against a model/org without fast-mode access, the API
    returns a normal error rather than silently downgrading; keep it off unless
    you have access and want the latency/cost trade-off (best for latency-
    sensitive callers such as gptme-voice).
    """
    enabled = os.environ.get(ENV_FAST_MODE, "").lower() in ("1", "true", "yes")
    if not enabled:
        return {}
    logger.debug("Anthropic fast mode enabled (speed=fast)")
    return {"extra_body": {"speed": "fast"}}


def _normalize_effort_level(effort: str) -> _EffortLevel:
    level = effort.strip().lower()
    if level not in _THINKING_EFFORT_BUDGETS:
        valid = ", ".join(_THINKING_EFFORT_BUDGETS)
        raise ValueError(
            f"Invalid {ENV_THINKING_EFFORT} value: {effort!r}. Must be one of: {valid}."
        )
    return cast(_EffortLevel, level)


def _resolve_effort_level() -> _EffortLevel | None:
    """Return the raw effort level from ``GPTME_THINKING_EFFORT``, or ``None``.

    Returns ``None`` when the env var is not set (i.e. the budget is driven
    by ``GPTME_REASONING_BUDGET`` instead).

    Reads via ``get_config().get_env()`` for the same thread-scoping reason as
    ``_resolve_thinking_budget()`` above.
    """
    from ..config import get_config  # fmt: skip

    effort = get_config().get_env(ENV_THINKING_EFFORT)
    if effort is None:
        return None
    return _normalize_effort_level(effort)


def _effective_effort_level(*, use_thinking: bool) -> _EffortLevel | None:
    """Return the effort level that actually shaped the request, or ``None``.

    The level is effective whenever thinking is on and ``GPTME_THINKING_EFFORT``
    is set: on SDKs with ``output_config`` it is sent verbatim, on older SDKs
    it selects the ``budget_tokens`` value. With thinking off (model, tools,
    or ``max_tokens`` clamping disabled it) the level had no effect.
    """
    if not use_thinking:
        return None
    return _resolve_effort_level()


def _stamp_reasoning_effort(
    metadata: MessageMetadata | None, model: str, level: _EffortLevel | None
) -> MessageMetadata | None:
    """Attach ``reasoning_effort`` to message metadata when a level applied."""
    if level is None:
        return metadata
    if metadata is None:
        metadata = {"model": model}
    metadata["reasoning_effort"] = level
    return metadata


class _HasModel(Protocol):
    @property
    def model(self) -> object: ...


def _served_model_of(message: _HasModel) -> str | None:
    """Return the provider-reported ``message.model`` if it is a non-empty string."""
    if not hasattr(message, "model"):
        return None
    value = message.model
    if isinstance(value, str) and value.strip():
        return value
    return None


def _stamp_served_model(
    metadata: MessageMetadata | None, model: str, served_model: str | None
) -> MessageMetadata | None:
    """Attach ``served_model`` (the model id Anthropic reported) when present.

    Recorded even when it equals the requested model: presence means verified,
    absence means the response did not report a model.
    """
    if served_model is None:
        return metadata
    if metadata is None:
        metadata = {"model": model}
    metadata["served_model"] = served_model
    return metadata


def _partial_stream_metadata(
    model: str,
    usage: _UsageMetrics | None,
    *,
    use_thinking: bool,
    served_model: str | None = None,
) -> MessageMetadata:
    """Fallback metadata for callers that close the stream before ``message_delta``.

    Anthropic's ``message_start`` carries input/cache counts; the request's
    reasoning effort is known locally and must be recorded here too, otherwise
    ``break_on_tooluse`` drops it when ``_StreamWithMetadata`` falls back to
    this partial dict.
    """
    metadata: MessageMetadata = {"model": model}
    if served_model is not None:
        metadata["served_model"] = served_model
    if usage is not None:
        partial_usage: UsageData = {}
        if (v := usage.input_tokens) is not None:
            partial_usage["input_tokens"] = v
        if (v := usage.cache_read_input_tokens) is not None:
            partial_usage["cache_read_tokens"] = v
        if (v := usage.cache_creation_input_tokens) is not None:
            partial_usage["cache_creation_tokens"] = v
        if partial_usage:
            metadata["usage"] = partial_usage
    return (
        _stamp_reasoning_effort(
            metadata, model, _effective_effort_level(use_thinking=use_thinking)
        )
        or metadata
    )


class _OutputConfig(TypedDict):
    effort: _EffortLevel


class _OutputConfigKwargs(TypedDict, total=False):
    output_config: "anthropic.types.OutputConfigParam"


def _output_config_kwargs(*, use_thinking: bool) -> _OutputConfigKwargs:
    if not (use_thinking and _HAS_OUTPUT_CONFIG):
        return {}

    effort_level = _resolve_effort_level()
    if effort_level is None:
        return {}

    return {"output_config": {"effort": effort_level}}


class _ChatOptionalParams(TypedDict, total=False):
    tools: list["anthropic.types.ToolParam"]
    thinking: "anthropic.types.ThinkingConfigParam"


def _matches_model(model: str, models: frozenset[str]) -> bool:
    """Match model names with optional vendor prefixes and release suffixes.

    Only a purely numeric suffix is treated as a dated release of ``known``
    (e.g. ``claude-sonnet-5-5-20260928`` -> ``claude-sonnet-5-5``). A
    hyphenated non-numeric suffix names a *different* model
    (``claude-sonnet-5-5-mini``), which must not inherit its thinking mode.
    """
    base = model.rsplit("/", 1)[-1]
    return base in models or any(
        base.startswith(known + "-") and base[len(known) + 1 :].isdigit()
        for known in models
    )


def _requires_adaptive_thinking(model: str) -> bool:
    """Return True if ``model`` rejects legacy ``thinking.type=enabled`` with 400.

    Such models only accept adaptive thinking (``thinking.type=adaptive``)
    plus ``output_config.effort``.  Handles bare names, vendor prefixes, and
    Anthropic's dated-release suffixes (e.g. ``claude-opus-4-7-20260401``).
    """
    return _matches_model(model, _ADAPTIVE_THINKING_MODELS)


def _is_server_tool_block(block: object) -> bool:
    """A tool call that Anthropic runs itself (such as web search), or its result."""
    block_type = getattr(block, "type", None) or ""
    return block_type == "server_tool_use" or block_type.endswith("_tool_result")


def _thinking_can_be_disabled(model: str) -> bool:
    """Whether ``model`` needs, and accepts, an explicit ``disabled``.

    Only ``-0`` and an eight-digit date count as a release suffix: _matches_model
    would take ``claude-opus-5-5``, which always thinks, for ``claude-opus-5``.
    """
    base = re.sub(r"-(0|\d{8})$", "", model.rsplit("/", 1)[-1])
    return base in _THINKING_CAN_BE_DISABLED_MODELS


def _build_thinking_param(
    model: str, use_thinking: bool, thinking_budget: int
) -> "anthropic.types.ThinkingConfigParam | None":
    """Build the ``thinking`` kwarg for Anthropic's messages API.

    Returns ``None`` when legacy thinking is disabled so callers can substitute
    the SDK's ``NOT_GIVEN`` sentinel. Branches on model capability:

    - Adaptive-only models (Opus 4.7+): ``{"type": "adaptive"}`` (effort
      flows through ``output_config`` separately).
    - Claude 5 models request visible thinking summaries; Sonnet 5.5 uses
      ``between_tools`` when up-front thinking is disabled.
    - All other reasoning models: ``{"type": "enabled", "budget_tokens": N}``.
    """
    if _matches_model(model, frozenset({"claude-sonnet-5-5"})):
        # Sonnet 5.5 thinks by default; omission would ignore GPTME_REASONING=0.
        if not use_thinking:
            return {"type": "between_tools"}
        return {"type": "adaptive", "display": "summarized"}
    if not use_thinking:
        if _thinking_can_be_disabled(model):
            # Omission enables adaptive thinking; disabled is accepted at
            # high effort or below (we omit effort when thinking is off).
            return {"type": "disabled"}
        return None
    if _requires_adaptive_thinking(model):
        if _matches_model(
            model, _ALWAYS_THINKING_MODELS | _THINKING_CAN_BE_DISABLED_MODELS
        ):
            return {"type": "adaptive", "display": "summarized"}
        return {"type": "adaptive"}
    return {"type": "enabled", "budget_tokens": thinking_budget}


# Anthropic rejects ``budget_tokens`` below this with HTTP 400.
_MIN_THINKING_BUDGET = 1024


def _adjust_thinking_budget(
    max_tokens: int, thinking_budget: int, use_thinking: bool, model: str = ""
) -> tuple[int, bool]:
    """Clamp thinking_budget to fit within max_tokens for Anthropic's extended thinking.

    Anthropic requires max_tokens > budget_tokens when extended thinking is active.
    We honor the caller's max_tokens limit by reducing thinking_budget to fit,
    rather than inflating max_tokens (which defeats cost-saving intent).

    Always reserves at least _MIN_RESPONSE_TOKENS for the actual response;
    disables thinking entirely when max_tokens is too small to be useful.

    Adaptive-thinking models (Opus 4.7+) have no ``budget_tokens`` constraint.
    They skip clamping, except that models which accept it get thinking disabled
    for short responses that cannot fit the minimum legacy thinking allowance
    plus response reserve.
    """
    if not use_thinking:
        return thinking_budget, use_thinking
    if _requires_adaptive_thinking(model):
        # Adaptive thinking has no budget_tokens ceiling. Disable it for
        # short side-task responses, where the model allows that, instead of
        # letting thought exhaust the caller's budget before text.
        if (
            _thinking_can_be_disabled(model)
            and max_tokens < _MIN_THINKING_BUDGET + _MIN_RESPONSE_TOKENS
        ):
            return 0, False
        return thinking_budget, use_thinking
    if thinking_budget < _MIN_THINKING_BUDGET:
        logger.warning(
            "thinking_budget=%d is below Anthropic's minimum of %d; "
            "disabling extended thinking. Increase %s or unset it.",
            thinking_budget,
            _MIN_THINKING_BUDGET,
            ENV_REASONING_BUDGET,
        )
        return thinking_budget, False
    if max_tokens >= thinking_budget + _MIN_RESPONSE_TOKENS:
        return thinking_budget, use_thinking
    new_budget = max_tokens - _MIN_RESPONSE_TOKENS
    if new_budget < _MIN_THINKING_BUDGET:
        # Not enough room for the API's minimum thinking budget AND a useful
        # response — disable thinking rather than send a budget Anthropic
        # rejects with HTTP 400.
        logger.warning(
            "max_tokens=%d is too small to accommodate thinking tokens "
            "and a useful response (min %d tokens); "
            "disabling extended thinking. Increase max_tokens or unset %s.",
            max_tokens,
            _MIN_RESPONSE_TOKENS,
            ENV_REASONING_BUDGET,
        )
        return thinking_budget, False
    logger.warning(
        "max_tokens=%d cannot accommodate thinking_budget=%d; "
        "reducing thinking_budget to %d (reserving %d tokens for response). "
        "Set %s to a smaller value to avoid this.",
        max_tokens,
        thinking_budget,
        new_budget,
        _MIN_RESPONSE_TOKENS,
        ENV_REASONING_BUDGET,
    )
    return new_budget, use_thinking


def _should_use_thinking(model_meta: ModelMeta, tools: list[ToolSpec] | None) -> bool:
    """Determine if thinking mode should be enabled for the given model and tools.

    Note: Thinking mode is now supported with tool use. When enabled, assistant
    messages containing <think> tags will be converted to proper Anthropic
    thinking blocks in the content array.
    """
    # Opus 5.5 and Fable 5 cannot disable thinking; keep request/effort metadata honest.
    if _matches_model(model_meta.model, _ALWAYS_THINKING_MODELS):
        return True

    # Support environment variable to override reasoning behavior. Read through
    # the config, not os.environ: a subagent's context-local reasoning_effort
    # override must not touch the parent process's or any sibling's setting.
    from ..config import get_config  # fmt: skip

    env_reasoning = get_config().get_env(ENV_REASONING)
    if env_reasoning and env_reasoning.lower() in ("1", "true", "yes"):
        return True
    if env_reasoning and env_reasoning.lower() in ("0", "false", "no"):
        return False

    # Enable thinking for supported models regardless of tool use
    return model_meta.supports_reasoning


def _handle_anthropic_transient_error(
    e, attempt, max_retries, base_delay, generation=None
):
    """Handle Anthropic API transient errors with exponential backoff.

    Retries on:
    - 5xx server errors (500-599): Internal errors, bad gateway, service unavailable, etc.
    - 429 rate limit errors: Should back off and retry
    - Error messages containing 'overload', 'internal', 'timeout': Known transient issues
    """
    # Allow tests to override max_retries via environment variable
    # This breaks out of the retry loop early to prevent test timeouts
    from anthropic import APIConnectionError, APIStatusError  # fmt: skip

    test_max_retries_str = os.environ.get("GPTME_TEST_MAX_RETRIES")
    if test_max_retries_str:
        try:
            test_max_retries = int(test_max_retries_str)
        except ValueError as parse_err:
            raise ValueError(
                f"Invalid GPTME_TEST_MAX_RETRIES value: {test_max_retries_str!r}. "
                "Must be a valid integer."
            ) from parse_err
        if attempt >= test_max_retries - 1:
            logger.warning(
                f"Test max_retries={test_max_retries} reached (attempt {attempt + 1}), not retrying"
            )
            raise e

    from .recovery import is_deterministic_request_error

    # Malformed URL / illegal header: every retry fails the same way.
    if is_deterministic_request_error(e):
        raise e

    # Check if this is a transient error we should retry
    should_retry = False
    if isinstance(e, APIStatusError):
        # Retry on all 5xx server errors (transient)
        if 500 <= e.status_code < 600:
            should_retry = True
        # Retry on 408 (request timeout), 409 (conflict) and 429 (rate limit),
        # matching the SDK's own retry policy
        elif e.status_code in (408, 409, 429):
            should_retry = True
        # Also check error message for known transient issues
        elif hasattr(e, "message"):
            error_msg = str(e.message).lower()
            if any(
                keyword in error_msg for keyword in ["overload", "internal", "timeout"]
            ):
                should_retry = True
    # Connection errors and timeouts (APITimeoutError subclasses APIConnectionError),
    # plus httpx transport errors such as "peer closed connection without sending
    # complete message body". SDK retries are disabled, so this is the only retry layer.
    elif isinstance(
        e, APIConnectionError | RemoteProtocolError | NetworkError | TimeoutException
    ):
        should_retry = True

    # Re-raise if not transient or max retries reached
    if (
        not should_retry
        or attempt == max_retries - 1
        or outlasts_retries(e, max_retries - 1 - attempt)
    ):
        raise e

    delay = retry_delay_for_error(e, attempt, base_delay)
    status_code = getattr(e, "status_code", "unknown")
    logger.warning(
        f"Anthropic API transient error (status {status_code}), "
        f"retrying in {delay}s (attempt {attempt + 1}/{max_retries})"
    )
    if status_code in [200, "200"]:
        logger.warning(f"Status code was strangely 200. Error details: {e}")
    # Imported here: recovery imports the adapters' shared helpers.
    from .recovery import notify_retry, retry_wait_aborted

    notify_retry(attempt + 1, max_retries, e, delay)
    if backoff_wait(delay, generation, retry_wait_aborted):
        if request_aborted():
            raise RequestAborted("Subagent cancelled during provider retry") from e
        logger.warning("Retry backoff aborted, re-raising original error")
        raise e


_P = ParamSpec("_P")
_R = TypeVar("_R")


def retry_on_overloaded(
    max_retries: int | None = None, base_delay: float = DEFAULT_BASE_DELAY
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorator to retry functions on Anthropic API transient errors with exponential backoff.

    Handles 5xx server errors, rate limits, and other transient API issues.
    """

    def decorator(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            # Capture the retry generation once per call: if test teardown
            # interrupts pending retries after this point, every backoff wait
            # for this call aborts immediately (even attempts started later).
            generation = current_generation()
            from .recovery import recovery_active

            attempts = (
                1
                if recovery_active()
                else bounded_attempts(
                    max_retries if max_retries is not None else get_max_retries()
                )
            )
            last_error: Exception | None = None
            for attempt in range(attempts):
                # A thread-mode cancel must not start another request after the
                # in-flight one was aborted, including during retry backoff.
                if request_aborted():
                    raise RequestAborted("Subagent cancelled before provider request")
                # Do not start or retry a request after a thread-mode subagent's
                # deadline. The wrapped function performs the same check when it
                # computes the per-request timeout. If the deadline expires
                # during a backoff wait, chain the wait's original error so the
                # caller sees the underlying API failure, not a bare timeout.
                try:
                    _remaining_subagent_timeout()
                except TimeoutError:
                    if last_error is not None:
                        raise TimeoutError(
                            "Subagent deadline expired during retry backoff"
                        ) from last_error
                    raise
                try:
                    return func(*args, **kwargs)
                except RequestAborted:
                    raise
                except Exception as e:
                    if request_aborted():
                        raise RequestAborted(
                            "Subagent cancelled during provider request"
                        ) from e
                    last_error = e
                    _handle_anthropic_transient_error(
                        e, attempt, attempts, base_delay, generation=generation
                    )
            # _handle_anthropic_transient_error raises on last attempt,
            # but guard against silent None return if logic changes
            raise RuntimeError("retry exhausted without raising")  # pragma: no cover

        return wrapper

    return decorator


_Y = TypeVar("_Y")


def retry_generator_on_overloaded(
    max_retries: int | None = None, base_delay: float = DEFAULT_BASE_DELAY
) -> Callable[
    [Callable[_P, Generator[_Y, None, _R]]],
    Callable[_P, Generator[_Y, None, _R]],
]:
    """Decorator to retry generator functions on Anthropic API transient errors with exponential backoff.

    Handles 5xx server errors, rate limits, and other transient API issues.

    Note: Retries only happen if no content has been yielded yet. Once streaming
    has started, errors are raised immediately to prevent duplicate output.
    """

    def decorator(
        func: Callable[_P, Generator[_Y, None, _R]],
    ) -> Callable[_P, Generator[_Y, None, _R]]:
        @wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> Generator[_Y, None, _R]:
            # Capture the retry generation once per call (see retry_abort.py).
            generation = current_generation()
            from .recovery import recovery_active

            attempts = (
                1
                if recovery_active()
                else (max_retries if max_retries is not None else get_max_retries())
            )
            for attempt in range(attempts):
                has_yielded = False
                try:
                    gen = func(*args, **kwargs)
                    while True:
                        try:
                            value = next(gen)
                        except StopIteration as e:
                            # Generator finished normally, return its value
                            return e.value
                        # Mark as yielded BEFORE yielding to consumer
                        # This ensures we don't retry if consumer throws
                        has_yielded = True
                        yield value
                except Exception as e:
                    if has_yielded:
                        # Can't retry after streaming has started - would cause duplicates
                        raise
                    _handle_anthropic_transient_error(
                        e, attempt, attempts, base_delay, generation=generation
                    )
            # _handle_anthropic_transient_error raises on last attempt,
            # but guard against silent None return if logic changes
            raise RuntimeError("retry exhausted without raising")  # pragma: no cover

        return wrapper

    return decorator


def init(config):
    global _anthropic, _is_proxy
    from ..credentials import get_stored_api_key, missing_key_error

    proxy_url = config.get_env("LLM_PROXY_URL", None)
    proxy_key = config.get_env("LLM_PROXY_API_KEY")
    api_key = (
        proxy_key
        or config.get_env("ANTHROPIC_API_KEY")
        or get_stored_api_key("anthropic")
    )
    if not api_key:
        raise missing_key_error(
            "ANTHROPIC_API_KEY",
            "Environment variable ANTHROPIC_API_KEY not set in env/config or credentials.toml",
            "anthropic",
        )
    _init_anthropic(api_key, proxy_url, proxy_key)


def reinit(
    api_key: str, proxy_url: str | None = None, proxy_key: str | None = None
) -> None:
    """Reinitialize the Anthropic client with a new API key at runtime.

    Call this to switch credentials mid-session without restarting gptme.
    Both streaming and non-streaming calls use the same module-level client,
    so the old client is discarded and replaced.
    """
    if not api_key:
        raise ValueError("api_key must be non-empty")
    _init_anthropic(api_key, proxy_url, proxy_key)


def _init_anthropic(
    api_key: str,
    proxy_url: str | None = None,
    proxy_key: str | None = None,
) -> None:
    global _anthropic, _is_proxy, _anthropic_gptme, _anthropic_gptme_key
    proxy_key = proxy_key or None
    proxy_url = proxy_url or None

    # Discard the lazily-built gptme gateway client so it rebuilds from current
    # config on next use. _get_gptme_client only rebuilds when the device token
    # CHANGES; a mid-session reinit() that switches proxy/timeout config while the
    # device token stays the same would otherwise leave the gateway client pinned
    # to the stale base_url/timeout. Resetting here keeps it symmetric with the
    # primary _anthropic client this function rebuilds. (gptme#2876 follow-up.)
    _anthropic_gptme = None
    _anthropic_gptme_key = None

    from anthropic import NOT_GIVEN, Anthropic  # fmt: skip

    from ..config import get_config  # fmt: skip

    config = get_config()

    # Get configurable API timeout (default: client's own default of 10 minutes)
    timeout_str = config.get_env("LLM_API_TIMEOUT")
    timeout = parse_api_timeout(timeout_str, NOT_GIVEN)

    # LLM_PROXY_URL is the generic proxy (prefixes anthropic/ on the wire).
    # ANTHROPIC_BASE_URL is the SDK-native host override and must also work from
    # config.toml [env], not only os.environ (the SDK never reads gptme config).
    anthropic_base = proxy_url or config.get_env("ANTHROPIC_BASE_URL")
    _anthropic = Anthropic(
        api_key=api_key,
        # gptme's retry decorators own retries; see retry_policy
        max_retries=SDK_MAX_RETRIES,
        base_url=anthropic_base or None,
        timeout=timeout,
    )
    _is_proxy = proxy_url is not None


def get_client() -> "Anthropic | None":
    return _anthropic


# Separate Anthropic client for the gptme cloud gateway. Kept distinct from the
# primary `_anthropic` client so a session can mix a real `anthropic/...` model
# (real key) and a `gptme/anthropic/...` model (gateway + device token) without
# the two clobbering each other (no reinit thrash on model switch).
_anthropic_gptme: "Anthropic | None" = None
# Device token the cached client was built with, so we rebuild after a token
# refresh / re-login instead of holding a stale (eventually expired) credential.
_anthropic_gptme_key: str | None = None


def _request_client(via_gptme: bool) -> "Anthropic | None":
    """The client a request is sent with, and its key noted for a 401 message."""
    return record_sent_key(_get_gptme_client() if via_gptme else _anthropic)


def _get_gptme_client() -> "Anthropic":
    """Lazily build the Anthropic client pointed at the gptme.ai gateway.

    Uses the gptme device-token auth (sent as x-api-key) and the gateway base
    URL. The Supabase messages function ignores the SDK's trailing path, so the
    native Anthropic request lands on it and is forwarded verbatim to Anthropic.
    Rebuilt when the device token changes (cheap: get_api_key reads the cached
    token file) so a mid-session re-login takes effect.
    """
    global _anthropic_gptme, _anthropic_gptme_key
    from anthropic import NOT_GIVEN, Anthropic  # fmt: skip

    from ..config import get_config  # fmt: skip
    from .llm_gptme import get_api_key, get_base_url  # fmt: skip

    config = get_config()
    api_key = get_api_key(config)
    if _anthropic_gptme is None or _anthropic_gptme_key != api_key:
        timeout_str = config.get_env("LLM_API_TIMEOUT")
        timeout = parse_api_timeout(timeout_str, NOT_GIVEN)

        _anthropic_gptme = Anthropic(
            api_key=api_key,
            max_retries=SDK_MAX_RETRIES,
            base_url=get_base_url(config),
            timeout=timeout,
        )
        _anthropic_gptme_key = api_key
    return _anthropic_gptme


class CacheControl(TypedDict):
    type: Literal["ephemeral"]


def _make_schema_tool(
    output_schema: "type[BaseModel] | None",
) -> "anthropic.types.ToolParam | None":
    """Convert Pydantic BaseModel to Anthropic tool definition for constrained output."""
    if output_schema is None:
        return None

    # Extract JSON schema from Pydantic model
    json_schema = output_schema.model_json_schema()
    schema_name = output_schema.__name__

    # Convert to Anthropic tool definition
    return cast(
        "anthropic.types.ToolParam",
        {
            "name": f"return_{schema_name.lower()}",
            "description": f"Return structured output conforming to {schema_name} schema",
            "input_schema": json_schema,
        },
    )


def _chat_timeout() -> float:
    """Return the timeout for non-streaming Anthropic calls.

    Passing NOT_GIVEN triggers the SDK's streaming-required check when
    max_tokens > ~21k (expected_time > 10 min), which rejects non-streaming
    calls for 64k+ max_output models. An explicit float bypasses that check
    while still allowing long responses. Respects LLM_API_TIMEOUT; falls back
    to the SDK default (600s).
    """
    from ..config import get_config  # fmt: skip

    config = get_config()
    timeout_str = config.get_env("LLM_API_TIMEOUT")
    if not timeout_str:
        return 600.0
    return parse_api_timeout(timeout_str, 600.0)


def _compaction_betas_kwargs(messages: list[Message]) -> dict[str, Any]:
    """Replay of a provider-native compaction block requires the compaction
    beta on every request that carries the block. The regular
    ``messages.create``/``.stream`` endpoints have no ``betas`` parameter, so
    the flag is sent as an ``anthropic-beta`` request header instead."""
    if any(
        m.metadata and m.metadata.get("anthropic_compaction_block") for m in messages
    ):
        return {"extra_headers": {"anthropic-beta": "compact-2026-09-04"}}
    return {}


def _extra_headers_kwargs(messages: list[Message], client: Any) -> dict[str, Any]:
    """Merge every per-request header into one ``extra_headers`` kwarg.

    Combines the compaction beta flag with the gptme.ai proxy identity headers
    (conversation and instance id), which are added only when ``client`` points
    at the gptme proxy, never when it talks to Anthropic directly.
    """
    from .llm_gptme import gptme_proxy_headers  # fmt: skip

    headers: dict[str, str] = dict(
        _compaction_betas_kwargs(messages).get("extra_headers", {})
    )
    headers |= gptme_proxy_headers(getattr(client, "base_url", None))
    return {"extra_headers": headers} if headers else {}


@retry_on_overloaded()
def chat(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    output_schema: type[BaseModel] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    via_gptme: bool = False,
) -> tuple[str, MessageMetadata | None]:
    if temperature is not None or top_p is not None:
        logger.warning(
            "temperature and top_p are not supported by Anthropic SDK 1.x and will be ignored"
        )

    if not via_gptme and _anthropic is None:
        from ..config import get_config

        init(get_config())
    client = _request_client(via_gptme)
    if not client:
        raise RuntimeError("LLM not initialized")
    messages_dicts, system_messages, tools_dict = _prepare_messages_for_api(
        messages, tools, model=model
    )

    # Add schema tool for constrained output
    schema_tool: anthropic.types.ToolParam | None = _make_schema_tool(output_schema)
    if schema_tool:
        # Add schema tool to tools
        if tools_dict:
            tools_dict.append(schema_tool)
        else:
            tools_dict = [schema_tool]

        # Inject instruction in system messages
        schema_instruction = f"Use the {schema_tool['name']} tool to return your response in the required format."
        if system_messages:
            system_messages.append({"type": "text", "text": schema_instruction})
        else:
            system_messages = [{"type": "text", "text": schema_instruction}]

        # Inject instruction in last user message
        assert (
            output_schema is not None
        )  # schema_tool exists means output_schema is not None
        schema_name = output_schema.__name__
        messages_dicts = _inject_schema_instruction(messages_dicts, schema_name)

    api_model = f"anthropic/{model}" if (via_gptme or _is_proxy) else model

    model_meta = get_model(f"anthropic/{model}")
    use_thinking = _should_use_thinking(model_meta, tools)
    thinking_budget = _resolve_thinking_budget()
    max_tokens = (
        max_tokens if max_tokens is not None else (model_meta.max_output or 4096)
    )
    thinking_budget, use_thinking = _adjust_thinking_budget(
        max_tokens, thinking_budget, use_thinking, model=model
    )

    # Pass output_config.effort when the SDK supports it (>= 0.77) and
    # GPTME_THINKING_EFFORT is set.  This enables true xhigh/max semantics
    # (adaptive thinking) that budget_tokens cannot express.
    output_config_kwargs = _output_config_kwargs(use_thinking=use_thinking)
    thinking_param = _build_thinking_param(model, use_thinking, thinking_budget)

    # Recompute the remaining absolute deadline for every request and retry.
    # Cap against the selected client's actual timeout rather than current
    # thread config: subagents can change workspace config while reusing a
    # client created by the parent.
    _deadline_timeout = _remaining_subagent_timeout()
    if _deadline_timeout is not None:
        _call_timeout = subagent_request_timeout(client.timeout)
        assert _call_timeout is not None
    else:
        _call_timeout = _chat_timeout()

    send_client: Anthropic
    with bounded_client(client, "anthropic") as send_client:
        reserve_request(
            send_client,
            "anthropic",
            {"messages": messages_dicts, "system": system_messages},
        )
        from .recovery import recovery_remaining_seconds, reserve_recovery_request

        reserve_recovery_request()
        # chat() passes an explicit timeout to bypass the SDK's streaming
        # requirement; do not let it override bounded_client's deadline cap.
        timeout = _call_timeout
        if (remaining := recovery_remaining_seconds()) is not None:
            if isinstance(_call_timeout, (int, float)):
                timeout = cap_timeout(
                    send_client.timeout, min(_call_timeout, remaining)
                )
            else:
                timeout = cap_timeout(_call_timeout, remaining)
        optional_params: _ChatOptionalParams = {}
        if tools_dict:
            optional_params["tools"] = tools_dict
        if thinking_param is not None:
            optional_params["thinking"] = thinking_param
        # Eligibility is the original client, so a user-supplied transport is
        # not replaced. Timeout and redirects come from the bounded client: a
        # recovery deadline and redirect ban must survive the private HTTP/1
        # rebuild. max_retries=0 so the SDK cannot send again after a socket abort.
        send_http = getattr(send_client, "_client", None)
        follow = getattr(send_http, "follow_redirects", True)
        follow_redirects = follow if isinstance(follow, bool) else True
        raw_timeout = getattr(send_client, "timeout", None)
        http_timeout: float | Timeout | None
        match raw_timeout:
            case bool():
                http_timeout = None
            case int() | float():
                http_timeout = float(raw_timeout)
            case Timeout() | None:
                http_timeout = raw_timeout
            case _:
                http_timeout = None
        with owned_provider_client(
            http_timeout,
            follow_redirects=follow_redirects,
            http_client=getattr(client, "_client", None),
        ) as owned:
            caller = (
                send_client.with_options(http_client=owned, max_retries=0)
                if owned is not None
                else send_client
            )
            response: anthropic.types.Message = caller.messages.create(
                model=api_model,
                messages=messages_dicts,
                system=system_messages,
                max_tokens=max_tokens,
                **optional_params,
                **output_config_kwargs,
                **_extra_headers_kwargs(messages, caller),
                **_fast_mode_kwargs(),
                # Apply the subagent budget when present; ordinary calls still need
                # an explicit timeout to bypass the SDK's streaming-required check.
                timeout=timeout,
            )
    content = response.content
    has_reply = any(
        bool(block.text.strip())
        if block.type == "text"
        else block.type in ("thinking", "redacted_thinking", "tool_use")
        for block in content
    )
    metadata = _stamp_served_model(
        _stamp_reasoning_effort(
            _record_usage(
                response.usage,
                model,
                success=has_reply
                or _empty_stream_ends_turn(
                    response.usage,
                    model,
                    response.stop_reason,
                    received_output=any(b.type == "text" and b.text for b in content),
                ),
            ),
            model,
            _effective_effort_level(use_thinking=use_thinking),
        ),
        model,
        _served_model_of(response),
    )
    if response.stop_reason in _TRUNCATED_STOP_REASONS:
        logger.warning(
            "Anthropic response ended with stop_reason=%s; output may be truncated",
            response.stop_reason,
        )
        metadata = metadata or {"model": model}
        metadata["incomplete"] = True

    parsed_block = []
    for block in content:
        if block.type == "text":
            parsed_block.append(block.text)
        elif block.type == "redacted_thinking":
            parsed_block.append("<think redacted>\n\n</think redacted>\n\n")
        elif block.type == "thinking":
            # Embed signature so it survives serialisation and can be passed
            # back on the next API call (Anthropic requires it for multi-turn).
            footer = _thinking_footer(block.signature, block.thinking)
            parsed_block.append(f"<think>\n{block.thinking}\n{footer}\n</think>")
        elif block.type == "tool_use":
            parsed_block.append(
                f"\n@{canonical_tool_name(block.name)}({block.id}): "
                f"{json.dumps(block.input, ensure_ascii=False)}"
            )
        else:
            logger.warning("Unknown block: %s", str(block))

    return "\n".join(parsed_block), metadata


@retry_generator_on_overloaded()
def stream(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    output_schema: type[BaseModel] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    _partial: dict | None = None,
    via_gptme: bool = False,
) -> Generator[str, None, MessageMetadata | None]:
    client = _request_client(via_gptme)
    if not client:
        raise RuntimeError("LLM not initialized")
    with bounded_client(client, "anthropic") as send_client:
        return (
            yield from _stream_with_client(
                send_client,
                messages,
                model,
                tools,
                output_schema,
                max_tokens,
                temperature,
                top_p,
                _partial,
                via_gptme,
            )
        )


def _stream_with_client(
    client: Any,
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    output_schema: type[BaseModel] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    _partial: dict | None = None,
    via_gptme: bool = False,
) -> Generator[str, None, MessageMetadata | None]:
    import anthropic.types  # fmt: skip
    from anthropic import NOT_GIVEN  # fmt: skip

    if temperature is not None or top_p is not None:
        logger.warning(
            "temperature and top_p are not supported by Anthropic SDK 1.x and will be ignored"
        )

    # Variable to capture metadata from usage recording
    captured_metadata: MessageMetadata | None = None
    # Model id Anthropic reports on message_start (message.model).
    served_model: str | None = None
    # Usage reported on message_start; message_delta may omit these fields.
    start_usage: _UsageMetrics | None = None
    # Track the signature for the current thinking block so it can be embedded
    # in the output before </think> for round-trip preservation.
    _current_block_signature: str | None = None
    _current_thinking: list[str] = []

    messages_dicts, system_messages, tools_dict = _prepare_messages_for_api(
        messages, tools, model=model
    )

    # Add schema tool for constrained output
    schema_tool: anthropic.types.ToolParam | None = _make_schema_tool(output_schema)
    if schema_tool:
        # Add schema tool to tools
        if tools_dict:
            tools_dict.append(schema_tool)
        else:
            tools_dict = [schema_tool]

        # Inject instruction in system messages
        schema_instruction = f"Use the {schema_tool['name']} tool to return your response in the required format."
        if system_messages:
            system_messages.append({"type": "text", "text": schema_instruction})
        else:
            system_messages = [{"type": "text", "text": schema_instruction}]

        # Inject instruction in last user message
        assert (
            output_schema is not None
        )  # schema_tool exists means output_schema is not None
        schema_name = output_schema.__name__
        messages_dicts = _inject_schema_instruction(messages_dicts, schema_name)

    api_model = f"anthropic/{model}" if (via_gptme or _is_proxy) else model

    model_meta = get_model(f"anthropic/{model}")
    use_thinking = _should_use_thinking(model_meta, tools)
    thinking_budget = _resolve_thinking_budget()
    max_tokens = (
        max_tokens if max_tokens is not None else (model_meta.max_output or 4096)
    )
    thinking_budget, use_thinking = _adjust_thinking_budget(
        max_tokens, thinking_budget, use_thinking, model=model
    )

    output_config_kwargs = _output_config_kwargs(use_thinking=use_thinking)
    thinking_param = _build_thinking_param(model, use_thinking, thinking_budget)

    from .recovery import reserve_recovery_request  # fmt: skip

    saw_message_stop = False
    stop_reason: str | None = None
    native_pending: list[str] | None = None
    # Whether the current tool_use block streamed any argument JSON; a
    # no-argument call (e.g. ``complete``) may stream none at all.
    tool_json_emitted = False
    # Argument JSON streamed so far for the current tool_use block. A block
    # also stops when the token cap cut it off mid-arguments, so this is what
    # tells a finished call from a truncated one.
    tool_json_parts: list[str] = []
    # Inside a tool call that Anthropic runs itself, such as its web search.
    in_server_tool = False
    # (index into native_pending, tool name) of a tool_use block that no later
    # block has followed, so a truncated reply may have cut it off.
    last_tool_call: tuple[int, str] | None = None
    received_output = False
    has_reply = False  # received output that is more than whitespace

    def _emit(text: str) -> Generator[str, None, None]:
        nonlocal received_output, has_reply
        received_output = received_output or bool(text)
        has_reply = has_reply or bool(text.strip())
        # Preserve order after the first native call, withholding executable
        # syntax until message_stop and stop_reason show which calls completed.
        if native_pending is not None:
            native_pending.append(text)
        else:
            yield text

    reserve_recovery_request()
    with client.messages.stream(  # type: ignore[call-arg]
        model=api_model,
        messages=messages_dicts,
        system=system_messages,
        max_tokens=max_tokens,
        tools=tools_dict or NOT_GIVEN,  # type: ignore[arg-type]
        thinking=thinking_param if thinking_param is not None else NOT_GIVEN,  # type: ignore[arg-type]
        **output_config_kwargs,  # type: ignore[arg-type]
        **_fast_mode_kwargs(),
        **_extra_headers_kwargs(messages, client),
    ) as stream:
        for chunk in stream:
            match chunk.type:
                case "content_block_start":
                    chunk = cast(anthropic.types.RawContentBlockStartEvent, chunk)
                    block = chunk.content_block
                    # Blocks are streamed one at a time: a new one means the
                    # previous tool call was written out in full.
                    last_tool_call = None
                    in_server_tool = block.type == "server_tool_use"
                    if isinstance(block, anthropic.types.ToolUseBlock):
                        tool_use = block
                        if native_pending is None:
                            native_pending = []
                        tool_json_emitted = False
                        tool_json_parts = []
                        tool_name = canonical_tool_name(tool_use.name)
                        last_tool_call = (len(native_pending), tool_name)
                        yield from _emit(f"\n@{tool_name}({tool_use.id}): ")
                    elif isinstance(block, anthropic.types.ThinkingBlock):
                        _current_thinking = []
                        yield from _emit("<think>\n")
                    elif isinstance(block, anthropic.types.RedactedThinkingBlock):
                        yield from _emit("<think redacted>\n")
                    elif isinstance(block, anthropic.types.TextBlock):
                        if block.text:
                            logger.warning("unexpected text block: %s", block.text)
                    elif _is_server_tool_block(block):
                        pass  # not ours to run, and not part of the reply
                    else:
                        logger.warning("Unknown block type: %s", block)
                case "content_block_delta":
                    chunk = cast(anthropic.types.RawContentBlockDeltaEvent, chunk)
                    delta = chunk.delta
                    if isinstance(delta, anthropic.types.TextDelta):
                        if delta.text is not None:
                            yield from _emit(delta.text)
                    elif isinstance(delta, anthropic.types.ThinkingDelta):
                        if delta.thinking is not None:
                            _current_thinking.append(delta.thinking)
                            yield from _emit(delta.thinking)
                    elif isinstance(delta, anthropic.types.InputJSONDelta):
                        if delta.partial_json and not in_server_tool:
                            tool_json_emitted = True
                            tool_json_parts.append(delta.partial_json)
                            yield from _emit(delta.partial_json)
                    elif isinstance(delta, anthropic.types.SignatureDelta):
                        # Capture signature for embedding in the closing </think> tag.
                        _current_block_signature = delta.signature
                    elif isinstance(delta, anthropic.types.CitationsDelta):
                        # Citation from web search results
                        if (
                            hasattr(delta, "citation")
                            and delta.citation
                            and hasattr(delta.citation, "url")
                        ):
                            yield from _emit(f"\n📎 Source: {delta.citation.url}\n")
                    else:
                        logger.warning("Unknown delta type: %s", delta)
                case "content_block_stop":
                    stop_chunk = cast(anthropic.types.ContentBlockStopEvent, chunk)
                    stop_block = getattr(stop_chunk, "content_block", None)
                    if isinstance(stop_block, anthropic.types.TextBlock):
                        pass
                    elif isinstance(stop_block, anthropic.types.ToolUseBlock):
                        if not tool_json_emitted:
                            # Without an argument object the call header is
                            # not parsed as a tool call; match chat()'s
                            # json.dumps(block.input).
                            yield from _emit(json.dumps(stop_block.input or {}))
                            tool_json_emitted = True
                        # A block stops even when the token cap cut it off
                        # mid-arguments, so the stop alone does not prove the
                        # call finished. Only a parseable argument object does;
                        # otherwise keep it marked as the possibly-cut call.
                        # An empty fragment set is deliberately left marked:
                        # it is the no-argument call, but it is also what a cap
                        # landing right after ``content_block_start`` leaves, so
                        # only the truncation branch can decide, and it withholds
                        # a call it cannot prove finished.
                        if (
                            tool_json_parts
                            and last_tool_call is not None
                            and _is_complete_tool_json("".join(tool_json_parts))
                        ):
                            last_tool_call = None
                    elif isinstance(stop_block, anthropic.types.ThinkingBlock):
                        # Embed the signature so it's preserved in message history
                        # and can be passed back to the API on subsequent turns.
                        if _current_block_signature:
                            footer = _thinking_footer(
                                _current_block_signature, "".join(_current_thinking)
                            )
                            yield from _emit(f"\n{footer}")
                            _current_block_signature = None
                        yield from _emit("\n</think>\n\n")
                    elif isinstance(stop_block, anthropic.types.RedactedThinkingBlock):
                        yield from _emit("\n</think redacted>\n\n")
                    elif _is_server_tool_block(stop_block):
                        pass
                    else:
                        logger.warning("Unknown stop block: %s", stop_block)
                case "text":
                    # full text message
                    pass
                case "message_start":
                    chunk = cast(
                        anthropic.types.MessageStartEvent,
                        chunk,
                    )
                    served_model = _served_model_of(chunk.message) or served_model
                    start_usage = chunk.message.usage
                    # Capture input/cache token counts (and the request's
                    # reasoning effort) as a fallback for callers that break
                    # the stream before message_delta arrives (e.g.
                    # break_on_tooluse).  Written into the shared _partial
                    # dict; _StreamWithMetadata reads it in its finally block.
                    if _partial is not None:
                        _partial["metadata"] = _partial_stream_metadata(
                            model,
                            chunk.message.usage,
                            use_thinking=use_thinking,
                            served_model=served_model,
                        )
                case "message_delta":
                    chunk = cast(anthropic.types.MessageDeltaEvent, chunk)
                    stop_reason = chunk.delta.stop_reason
                    # Record usage from message_delta which contains the final/cumulative usage
                    # and capture metadata for message attachment
                    # A reply whose tool calls are rejected below still
                    # costs tokens, but is not a successful request. Nor is an
                    # empty one, unless the caller accepts it as the end of the
                    # turn. All content blocks precede this event.
                    merged_usage = _merge_stream_usage(start_usage, chunk.usage)
                    captured_metadata = _record_usage(
                        merged_usage,
                        model,
                        success=(
                            native_pending is None
                            or stop_reason == "tool_use"
                            or stop_reason in _TRUNCATED_STOP_REASONS
                        )
                        and (
                            has_reply
                            or _empty_stream_ends_turn(
                                merged_usage,
                                model,
                                stop_reason,
                                received_output=received_output,
                            )
                        ),
                    )
                case "message_stop":
                    saw_message_stop = True
                case _:
                    # print(f"Unknown chunk type: {chunk.type}")
                    pass

    # This runs on exhaustion, never on a consumer's early generator.close().
    if not saw_message_stop:
        raise RemoteProtocolError(
            "Anthropic stream ended without terminal message_stop"
        )
    # Built before the final yield: break_on_tooluse closes the generator there,
    # so the return value is never read and _StreamWithMetadata falls back to
    # the shared _partial dict.
    metadata = _stamp_served_model(
        _stamp_reasoning_effort(
            captured_metadata,
            model,
            _effective_effort_level(use_thinking=use_thinking),
        ),
        model,
        served_model,
    )
    if stop_reason in _TRUNCATED_STOP_REASONS:
        logger.warning(
            "Anthropic stream ended with stop_reason=%s; output may be truncated",
            stop_reason,
        )
        metadata = metadata or {"model": model}
        metadata["incomplete"] = True
    if _partial is not None and metadata is not None:
        # Every outcome, not only truncation: the withheld native tool-call
        # chunk is yielded after this point, so a consumer that closes there
        # would otherwise keep the message_start fallback (no output tokens).
        _partial["metadata"] = metadata
    if native_pending:
        if stop_reason in _TRUNCATED_STOP_REASONS:
            # Keep the calls that finished, so the turn makes progress, and
            # tell the model about the one that did not. Raising here would
            # discard the whole reply, and asking again hits the same limit.
            if last_tool_call is not None:
                start, name = last_tool_call
                logger.warning(
                    "Anthropic reply hit %s; not running the unfinished %s call",
                    stop_reason,
                    name,
                )
                notice = (
                    f"\n[The last `{name}` tool call in this reply was cut off "
                    f"({stop_reason}) and was not run. Retry with less output, "
                    "e.g. split a large write into several calls.]\n"
                )
                # Ahead of the finished calls: break_on_tooluse stops reading
                # at the first one, and history conversion drops text that
                # follows the last.
                del native_pending[start:]
                native_pending.insert(0, notice)
        elif stop_reason != "tool_use":
            # Another known terminal reason (e.g. refusal) is not a
            # transport failure: replaying with the same cap can charge for
            # the same unfinished call repeatedly. Missing reasons remain
            # protocol errors, eligible for the normal transport retry policy.
            message = (
                f"Anthropic tool stream ended with stop_reason={stop_reason!r}; "
                "withholding unfinished tool calls"
            )
            if stop_reason is None:
                raise RemoteProtocolError(message)
            from anthropic import APIError  # fmt: skip

            raise APIError(message, request=stream.response.request, body=None)
        yield "".join(native_pending)

    # Return the captured metadata (accessible via StopIteration.value)
    return metadata


def _thinking_checksum(thinking: str) -> str:
    return f"{zlib.crc32(thinking.encode(errors='surrogatepass')):08x}"


def _thinking_footer(signature: str, thinking: str) -> str:
    """Comments persisted inside a thinking block, just before its closing tag.

    The length and checksum go in a second ``think-sig`` comment: older releases
    read the signature from the first one and strip both, and display code hides
    both. The checksum keeps a stale length from framing some other span.
    """
    return (
        f"<!-- think-sig: {signature} -->\n<!-- think-sig: "
        f"chars={len(thinking)} crc32={_thinking_checksum(thinking)} -->"
    )


def _extract_thinking_content(
    content: str | list,
    *,
    leading_unsigned: bool = True,
) -> tuple[list[tuple[str, str]], str]:
    """Extract thinking content from <think>/<thinking> tags.

    Handles both string content and list of content blocks.
    Also extracts the embedded ``<!-- think-sig: ... -->`` signature comment
    that is injected by ``chat()`` and ``stream()`` to preserve the Anthropic
    thinking-block signature across message serialisation.

    A leading unsigned ``<think>`` span is treated as reasoning when
    ``leading_unsigned`` is True. Display callers such as ``/btw`` pass False
    so a literal tag example that starts the answer is not deleted.

    Returns:
        Tuple of (thinking_blocks, remaining_content_without_tags) where
        thinking_blocks is a list of (thinking_text, signature) per block
        (signature is empty string if none was embedded), and
        remaining_content_without_tags is the text with all thinking tags removed.
    """
    import re

    # Handle list content (e.g., [{"type": "text", "text": "..."}])
    text_content = ""
    if isinstance(content, list):
        text_parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        text_content = "\n".join(text_parts)
    elif isinstance(content, str):
        text_content = content

    if not text_content:
        return [], ""

    # Only blocks gptme itself produced are thinking: a block carrying the
    # embedded signature comment (interleaved or not), or a leading block with
    # nothing but whitespace or other thinking before it. A literal
    # ``<think>`` later in prose or inside tool-call arguments is message
    # content and must survive; stripping it altered tool arguments and, when
    # the span crossed a tool call, dropped a tool_use whose tool_result was
    # still sent (gptme/gptme#5218 item 11).
    # Length-framed blocks preserve arbitrary reasoning, including complete
    # examples of this very syntax. Compute their exact opening position from
    # the footer rather than interpreting anything inside the signed body.
    framed_blocks: dict[int, tuple[int, str, str]] = {}
    # A signature may be line-wrapped, but never contains a comment delimiter.
    signature_comment = r"<!-- think-sig: ((?:(?!<!--|-->).)*?) -->"
    footer_pattern = re.compile(
        rf"\n{signature_comment}\n"
        r"<!-- think-sig: chars=([0-9]{1,12}) crc32=([0-9a-f]{8}) -->\n"
        r"</(think|thinking)>",
        re.DOTALL,
    )
    for footer in footer_pattern.finditer(text_content):
        body_start = footer.start() - int(footer.group(2))
        opening = f"<{footer.group(4)}>\n"
        start = body_start - len(opening)
        if start >= 0 and text_content[start:body_start] == opening:
            body = text_content[body_start : footer.start()]
            if _thinking_checksum(body) == footer.group(3):
                framed_blocks[start] = (footer.end(), body, footer.group(1))
    framed_starts = sorted(framed_blocks)

    # Legacy signed blocks lack a length (and an edited block no longer matches
    # its length and checksum); accept inline quoted tags and calls, but a
    # whole-line opener remains ambiguous with a subsequent real block. The first
    # signature comment must be the footer: neither it, a whole-line opener, nor a
    # length-framed opener can be crossed, so legacy/literal openers cannot
    # consume the signature belonging to a later block.
    signed_pattern = re.compile(
        r"<(think|thinking)>\n"
        r"(?:((?:(?!<!-- think-sig: |\n<(?:think|thinking)>\n).)*?)\n)?"
        rf"{signature_comment}"
        r"(?:\n<!-- think-sig: chars=[0-9]+ crc32=[0-9a-f]{8} -->)?\n</\1>\s*",
        re.DOTALL,
    )
    # Leading unsigned reasoning may mention tags and quote calls. After a block
    # opener it ends at the first closer that ends its line, which cannot sit
    # inside tool-call JSON, unless a call follows an earlier closer. Any other
    # form stops at the next tag or tool call.
    unsigned_block_pattern = re.compile(
        r"<(think|thinking)>\n((?:(?!<(?:think|thinking)>\n).)*?)"
        r"</\1>(?=[^\S\n]*(?:\n|\Z))\s*",
        re.DOTALL,
    )
    unsigned_inline_pattern = re.compile(
        r"<(think|thinking)>((?:(?!<(?:think|thinking)>).)*?)</\1>\s*",
        re.DOTALL,
    )
    first_closer_pattern = re.compile(r"<(think|thinking)>(.*?)</\1>\s*", re.DOTALL)
    opener_pattern = re.compile(r"<(?:think|thinking)>")
    last_signature = text_content.rfind("<!-- think-sig: ")
    thinking_blocks: list[tuple[str, str]] = []
    kept: list[str] = []
    pos = 0
    search_from = 0
    leading = True

    # Calls are searched for once each, not once per opener, so a reply full of
    # literal tags is not rescanned for every one of them.
    def next_call(start: int) -> tuple[int, int | None]:
        """Start and JSON end of the next tool call, past the end if none."""
        match = toolcall_re.search(text_content, start)
        if not match:
            return len(text_content), None
        return match.start(), find_json_end(text_content, match.start(3))

    def has_complete_call(start: int, end: int) -> bool:
        while found := toolcall_re.search(text_content, start, end):
            start = found.start(3)
            json_end = find_json_end(text_content, start)
            if json_end is not None and json_end <= end:
                return True
        return False

    def unsigned_block(start: int) -> re.Match[str] | None:
        """The leading unsigned reasoning block opening at ``start``, if any."""
        block = unsigned_block_pattern.match(text_content, start)
        if not block:
            return unsigned_inline_pattern.match(text_content, start, call_start)
        first = first_closer_pattern.match(text_content, start)
        # A call after an earlier closer may be real. Dropping it would orphan its
        # tool_result, so end the reasoning at that closer instead.
        # An unfinished example is never executed, so it has no result to orphan.
        if first and has_complete_call(first.end(2), block.end(2)):
            return first
        return block

    def after_block(start: int, end: int) -> int:
        """Where to resume after removing the block spanning ``start:end``.

        Trailing whitespace goes with the block unless the kept text before it
        does not end its line. A tool call after interleaved thinking would
        otherwise join the previous call's JSON line and stop being parsed.
        """
        before = next((part for part in reversed(kept) if part), "")
        if not before or before.endswith("\n"):
            return end
        return start + len(text_content[start:end].rstrip())

    call_start, call_end = next_call(0)
    while search_from < len(text_content):
        opener = opener_pattern.search(text_content, search_from)
        if call_start < search_from:
            call_start, call_end = next_call(search_from)
        if call_end is not None and (opener is None or call_start < opener.start()):
            # Outside reasoning, complete JSON is opaque too, including
            # literal tags and signature-looking strings in tool arguments.
            search_from = call_end
            leading = False
            continue
        if opener is None:
            break
        if leading and text_content[search_from : opener.start()].strip():
            leading = False
        framed = framed_blocks.get(opener.start())
        if framed:
            end, block, signature = framed
            while end < len(text_content) and text_content[end].isspace():
                end += 1
            kept.append(text_content[pos : opener.start()])
            pos = search_from = after_block(opener.start(), end)
            thinking_blocks.append((block, signature))
            continue
        next_framed = bisect_right(framed_starts, opener.start())
        limit = (
            framed_starts[next_framed]
            if next_framed < len(framed_starts)
            else len(text_content)
        )
        # Without a signature further on, don't scan ahead looking for one.
        match = (
            signed_pattern.match(text_content, opener.start(), limit)
            if opener.start() < last_signature
            else None
        )
        if match:
            # Remove only the framing newline, never strip signed whitespace.
            block, signature = match.group(2) or "", match.group(3).strip()
        elif leading_unsigned and leading and (match := unsigned_block(opener.start())):
            block, signature = match.group(2).strip(), ""
        else:
            search_from = opener.end()
            continue
        kept.append(text_content[pos : match.start()])
        pos = search_from = after_block(match.start(), match.end())
        if block or signature:
            thinking_blocks.append((block, signature))
    kept.append(text_content[pos:])
    cleaned_content = "".join(kept).strip()

    return thinking_blocks, cleaned_content


def _handle_tools(message_dicts: Iterable[dict]) -> Generator[dict, None, None]:
    pending_call_ids: set[str] = set()
    pending_notices: list[dict] = []
    for message in message_dicts:
        # Format tool result as expected by the model
        if message["role"] == "user" and "call_id" in message:
            modified_message = dict(message)
            modified_message["content"] = [
                {
                    "type": "tool_result",
                    "content": modified_message["content"],
                    "tool_use_id": modified_message.pop("call_id"),
                }
            ]
            yield modified_message
            pending_call_ids.discard(message["call_id"])
        # Find tool_use occurrences and format them as expected
        elif message["role"] == "assistant":
            yield from pending_notices
            pending_notices = []
            modified_message = dict(message)
            original_content = message["content"]

            # Extract thinking within each text block, keeping attachment labels
            # and images in their original order instead of flattening the list.
            cleaned_content: str | list = original_content
            thinking_blocks: list[tuple[str, str]] = []
            if isinstance(original_content, list):
                cleaned_content = []
                for part in original_content:
                    if part.get("type") == "text":
                        blocks, text = _extract_thinking_content(part["text"])
                        thinking_blocks.extend(blocks)
                        if text:
                            cleaned_content.append({**part, "text": text})
                    else:
                        cleaned_content.append(part)
            else:
                thinking_blocks, cleaned_content = _extract_thinking_content(
                    original_content
                )

            # Parse tool uses from the cleaned content (without thinking tags)
            content_parts, tool_uses = extract_tool_uses_from_assistant_message(
                cleaned_content,
                tool_format_override="tool",
                tool_use_to_content=lambda tooluse: {
                    "type": "tool_use",
                    "id": tooluse.call_id or "",
                    "name": native_tool_name(tooluse.tool),
                    "input": tooluse.kwargs or {},
                },
            )

            # Unsigned thinking is dropped below, so with no signed block and
            # no tool call there is nothing to convert: keep the original
            # blocks, visible <think> text and images included.
            if not any(sig for _, sig in thinking_blocks) and not tool_uses:
                pending_call_ids = set()
                yield modified_message
                continue

            # No tool call: the helper returns no parts, so keep the reply text.
            # Otherwise a signed thinking block would replace the whole answer.
            if not content_parts and not tool_uses and cleaned_content:
                content_parts = (
                    cleaned_content
                    if isinstance(cleaned_content, list)
                    else [{"type": "text", "text": cleaned_content}]
                )

            # Thinking comes first; text, images and tool calls retain their order.
            final_content: list[dict] = []

            # Add thinking blocks (must come first in Anthropic format).
            # The Anthropic API requires the signature field for thinking blocks in
            # multi-turn history; without it the request returns a 400 error.
            # We embed each block's signature as a <!-- think-sig: ... --> comment in
            # the serialised message content so it survives round-trips.
            # Each block is emitted separately to preserve per-block signatures.
            for thinking_text, thinking_signature in thinking_blocks:
                if thinking_signature:
                    final_content.append(
                        {
                            "type": "thinking",
                            "thinking": thinking_text,
                            "signature": thinking_signature,
                        }
                    )
                else:
                    # No signature available (legacy message or format mismatch).
                    # Skip the thinking block to avoid an Anthropic API 400 error.
                    logger.debug(
                        "Skipping thinking block in history: no signature available"
                    )

            # Add content parts, including tool uses in Anthropic format.
            for part in content_parts:
                if isinstance(part, str) and part.strip():
                    final_content.append({"type": "text", "text": part})
                elif isinstance(part, dict):
                    final_content.append(part)

            if final_content:
                modified_message["content"] = final_content

            pending_call_ids = {tool.call_id for tool in tool_uses if tool.call_id}
            yield modified_message
        elif pending_call_ids:
            # Hooks and partial tool output can precede the paired results.
            # Anthropic requires every tool_result before any text in that turn.
            pending_notices.append(message)
        else:
            yield from pending_notices
            pending_notices = []
            yield message

    yield from pending_notices


def _process_file(message_dict: dict) -> dict:
    """Process remaining file attachments (images only).

    Text files are already embedded by embed_attached_file_content() in
    prepare_messages(). Only non-text files (images, binaries) remain here.
    """
    message_content = message_dict["content"]

    # combines a content message with a list of files
    content: list[dict[str, Any]] = (
        message_content
        if isinstance(message_content, list)
        else [{"type": "text", "text": message_content}]
    )

    for f in message_dict.pop("files", []):
        previous_parts = len(content)
        result = process_image_file(f, content, max_size_mb=5, expand_user=True)
        if result is None:
            # Tell the model a file was attached unless the image helper already
            # supplied a diagnostic (such as a read error or size limit).
            if len(content) == previous_parts:
                content.append(
                    {
                        "type": "text",
                        "text": f"[WARNING: Model doesn't support viewing file: {encodable(Path(f).name)}]",
                    }
                )
            continue

        data, media_type = result
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": data,
                },
            }
        )

    message_dict["content"] = content
    return message_dict


def _supports_native_system_messages(model: str) -> bool:
    """Check if the model supports ``role: "system"`` messages in the messages array.

    Claude Opus 4.8+ accepts ``role: "system"`` entries after a user turn.
    Strip vendor/OpenRouter prefixes to the bare Anthropic model ID before
    comparing.
    """
    # Strip vendor prefix: "anthropic/claude-opus-4-8" -> "claude-opus-4-8",
    # "openrouter/anthropic/claude-opus-4-8" -> "claude-opus-4-8".
    # Then strip date suffixes: "claude-opus-4-8-20260401" -> "claude-opus-4-8".
    base = model.split("/")[-1]

    # Check if it's Opus 4.8 or a dated variant of it
    return base == "claude-opus-4-8" or base.startswith("claude-opus-4-8-")


def _transform_system_messages(
    messages: list[Message],
    model: str | None = None,
) -> tuple[list[Message], list["anthropic.types.TextBlockParam"]]:
    """Transform system messages into Anthropic's expected format.

    This function:
    1. Extracts the leading static system prompt messages as the main system prompt
    2. For models without native system-message support (< Opus 4.8): wraps
       subsequent system messages as ``<system>`` tags in user messages
    3. For Opus 4.8+: preserves system sections only after a user turn and
       before an assistant turn or the end of the history. Tool results always
       become user messages so _handle_tools can emit native tool_result blocks.
    4. Merges consecutive user messages
    5. Applies cache control to optimize performance

    Note: Anthropic allows up to 4 cache breakpoints in a conversation.
    We use this to cache:
    1. The static bootstrap prompt (if long enough)
    2. Earlier messages in multi-turn conversations

    Returns:
        tuple[list[Message], list[TextBlockParam]]: Transformed messages and system messages
    """
    from ..prompts import SYSTEM_PROMPT_CACHE_BOUNDARY

    if not messages or messages[0].role != "system":
        raise ValueError(
            f"First message must be a system message, got {messages[0].role if messages else 'empty list'}"
        )

    messages = messages.copy()
    system_prompt_parts = [messages.pop(0).content]

    # Anthropic only allows a single top-level system prompt. Fold the static
    # bootstrap prefix into that block so project/agent prompt files remain in
    # the cacheable prefix instead of being downgraded into a synthetic user
    # message that changes whenever context_cmd output changes.
    while (
        messages
        and messages[0].role == "system"
        and messages[0].call_id is None
        and messages[0].content != SYSTEM_PROMPT_CACHE_BOUNDARY
    ):
        system_prompt_parts.append(messages.pop(0).content)

    system_prompt = "\n\n".join(system_prompt_parts)

    native_system = model is not None and _supports_native_system_messages(model)

    i = 0
    while i < len(messages):
        message = messages[i]
        if message.role != "system":
            i += 1
            continue

        # Consecutive plain system messages form one section. Tool results
        # instead belong to the user turn, even on models with native support.
        end = i + 1
        if message.call_id is None:
            while (
                end < len(messages)
                and messages[end].role == "system"
                and messages[end].call_id is None
            ):
                end += 1
        keep_native = (
            native_system
            and message.call_id is None
            and i > 0
            and messages[i - 1].role == "user"
            and (end == len(messages) or messages[end].role == "assistant")
        )
        if not keep_native:
            for j in range(i, end):
                message = messages[j]
                content = (
                    f"<system>{message.content}</system>"
                    if message.call_id is None
                    else message.content
                )
                messages[j] = replace(message, role="user", content=content)
        i = end

    # find consecutive user role messages and merge them together
    messages_new: list[Message] = []
    while messages:
        message = messages.pop(0)
        if (
            messages_new
            and messages_new[-1].role == "user"
            and message.role == "user"
            and message.call_id == messages_new[-1].call_id
        ):
            messages_new[-1] = messages_new[-1].concat(message)
        else:
            messages_new.append(message)
    messages = messages_new
    system_messages: list[anthropic.types.TextBlockParam] = [
        {
            "type": "text",
            "text": system_prompt,
        }
    ]

    return messages, system_messages


def _spec2tool(
    spec: ToolSpec,
) -> "anthropic.types.ToolParam":
    name = native_tool_name(spec.name)

    # MCP-generated ToolSpecs carry their human-readable text in `desc`, with no
    # `instructions` or `instructions_format`, so get_instructions() is empty.
    # Fall back to `desc` like the OpenAI conversion, otherwise Anthropic sends
    # an empty tool description.
    description = (
        spec.instructions_format.get("tool")
        or spec.get_instructions("tool")
        or spec.desc
        or ""
    )

    # TODO: are input_schema and parameters the same? (both JSON Schema?)
    return cast(
        "anthropic.types.ToolParam",
        {
            "name": name,
            "description": truncate_tool_description(description, spec.name),
            "input_schema": parameters2dict(spec.parameters),
        },
    )


def _create_web_search_tool(max_uses: int = 5) -> dict[str, Any]:
    """Create Anthropic native web search tool definition.

    Args:
        max_uses: Maximum number of search cycles Claude can perform

    Returns:
        Tool definition for Anthropic web search
    """
    return {
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": max_uses,
    }


def _prepare_messages_for_api(
    messages: list[Message],
    tools: list[ToolSpec] | None,
    model: str | None = None,
) -> tuple[
    list["anthropic.types.MessageParam"],
    list["anthropic.types.TextBlockParam"],
    list["anthropic.types.ToolParam"] | None,
]:
    """Prepare messages for the Anthropic API.

    This function:
    1. Transforms system messages (model-aware for Opus 4.8+ native support)
    2. Handles file attachments
    3. Applies cache control
    4. Prepares tools

    Args:
        messages: List of messages to prepare
        tools: List of tool specifications
        model: Model identifier (used for feature detection, e.g. native system messages)

    Returns:
        tuple containing:
        - Prepared message dictionaries
        - System messages
        - Tool dictionaries (if tools provided)
    """
    # noreorder
    import anthropic.types  # fmt: skip

    # Signed compaction blocks are round-tripped as the first message, in
    # place of the history the provider already summarized. They never go
    # through text conversion.
    compaction_prefix: list[Message] = []
    rest: list[Message] = []
    for candidate in messages:
        if candidate.metadata and candidate.metadata.get("anthropic_compaction_block"):
            compaction_prefix.append(candidate)
        else:
            rest.append(candidate)
    if compaction_prefix:
        messages = rest

    # Transform system messages
    messages, system_messages = _transform_system_messages(messages, model=model)

    # Carry ephemeral identity through tool-result/notice reordering. An input
    # position no longer identifies the same message after _handle_tools().
    # This private marker is discarded when constructing the API payload below.
    messages_dicts = (
        _process_file({**data, "_ephemeral": message.ephemeral_ttl is not None})
        for message, data in zip(messages, msgs2dicts(messages))
    )

    # Prepare tools
    tools_dict = [_spec2tool(tool) for tool in tools] if tools else None

    # Add native web search tool if enabled
    web_search_enabled = not getattr(
        _native_web_search_off, "value", False
    ) and os.environ.get("GPTME_ANTHROPIC_WEB_SEARCH", "").lower() in (
        "1",
        "true",
        "yes",
    )
    if web_search_enabled:
        _max_uses_str = os.environ.get("GPTME_ANTHROPIC_WEB_SEARCH_MAX_USES", "5")
        try:
            max_uses = int(_max_uses_str)
        except ValueError as e:
            raise ValueError(
                f"Invalid GPTME_ANTHROPIC_WEB_SEARCH_MAX_USES value: {_max_uses_str!r}. "
                "Must be a valid integer."
            ) from e
        web_search_tool = _create_web_search_tool(max_uses=max_uses)
        if tools_dict is None:
            tools_dict = []
        tools_dict.append(cast("anthropic.types.ToolParam", web_search_tool))
        logger.info(f"Anthropic native web search enabled (max_uses={max_uses})")

    if tools_dict is not None:
        messages_dicts = _handle_tools(messages_dicts)

    # Apply cache control to optimize performance
    messages_dicts_new: list[anthropic.types.MessageParam] = []
    # Track the stable prefix in emitted order, including filtered messages.
    _seen_ephemeral = False
    _ephemeral_boundary_output_idx: int | None = None
    for msg in messages_dicts:
        content_parts: list[
            anthropic.types.TextBlockParam
            | anthropic.types.ImageBlockParam
            | anthropic.types.ToolUseBlockParam
            | anthropic.types.ToolResultBlockParam
        ] = []
        raw_content = (
            msg["content"]
            if isinstance(msg["content"], list)
            else [{"type": "text", "text": msg["content"]}]
        )

        for part in raw_content:
            if isinstance(part, dict):
                content_parts.append(cast(anthropic.types.TextBlockParam, part))
            else:
                content_parts.append({"type": "text", "text": str(part)})

        # Anthropic API rejects messages with trailing whitespace in the last assistant message.
        # We remove trailing whitespace from all assistant messages to ensure consistent requests for caching.
        if msg["role"] == "assistant":
            for item in content_parts:
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    item = cast(anthropic.types.TextBlockParam, item)
                    item["text"] = item["text"].rstrip()

        # Filter out empty text blocks to prevent API errors
        filtered_parts = []
        for part in content_parts:
            if part.get("type") == "text":
                text_content = part.get("text", "")
                # Skip empty text blocks
                if isinstance(text_content, str) and text_content.strip():
                    filtered_parts.append(part)
            else:
                # Keep all non-text parts
                filtered_parts.append(part)
        content_parts = filtered_parts

        # Record the boundary before potentially skipping this message.
        # The boundary is the last output index before the first ephemeral input,
        # so it must be captured regardless of whether this message has content.
        if msg.get("_ephemeral") and not _seen_ephemeral:
            _seen_ephemeral = True
            if messages_dicts_new:
                _ephemeral_boundary_output_idx = len(messages_dicts_new) - 1

        # Only add message if it has content (prevents Anthropic API error)
        if content_parts:
            messages_dicts_new.append({"role": msg["role"], "content": content_parts})
        else:
            logger.warning(
                f"Skipping message with role '{msg['role']}' - all content was filtered out"
            )

    # Apply cache control for Anthropic prompt caching
    # See: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
    messages_with_cache, system_with_cache = apply_cache_control(
        cast(list[dict], messages_dicts_new),
        cast(list[dict] | None, system_messages),
        ephemeral_boundary_idx=_ephemeral_boundary_output_idx,
    )
    messages_dicts_new = cast(list[anthropic.types.MessageParam], messages_with_cache)
    system_messages = cast(list[anthropic.types.TextBlockParam], system_with_cache)

    # Replay signed compaction blocks verbatim as the first message content.
    if compaction_prefix:
        blocks = [
            cast(dict, msg.metadata["anthropic_compaction_block"])
            for msg in compaction_prefix
            if msg.metadata
        ]
        messages_dicts_new.insert(
            0,
            cast(
                "anthropic.types.MessageParam",
                {"role": "user", "content": blocks},
            ),
        )

    return messages_dicts_new, system_messages, tools_dict
