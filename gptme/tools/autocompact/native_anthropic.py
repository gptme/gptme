"""Anthropic provider-native on-demand compaction.

When the model supports the ``compaction`` capability (Models API lookup), the
old prefix of the conversation is summarized by the provider itself via the
``compact-2026-09-04`` beta. The provider returns a single signed
``compaction`` content block, which is persisted losslessly in the checkpoint
message's metadata and replayed verbatim (as the first content block, with the
beta header) on every later Anthropic request.

When capability lookup fails or the provider returns no usable block, callers
fall back to the generic LLM checkpoint path.
"""

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from ...message import Message, MessageMetadata, UsageData

if TYPE_CHECKING:
    from anthropic.types.beta import (
        BetaCompactionConfigParam,
        BetaMessageParam,
        BetaToolUnionParam,
    )

if TYPE_CHECKING:
    from anthropic._client import Anthropic

    from ...llm.llm_anthropic import _UsageMetrics
    from ..base import ToolSpec

logger = logging.getLogger(__name__)

COMPACT_BETA = "compact-2026-09-04"
# ``max_tokens`` caps the whole call, including thinking before the summary.
COMPACT_MAX_TOKENS = 4096
# One retry with more room if the provider reports a ``max_tokens`` cut-off.
COMPACT_RETRY_MAX_TOKENS = 16000
_TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})
_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)

# Metadata key carrying the signed compaction block (round-tripped verbatim).
COMPACTION_BLOCK_KEY = "anthropic_compaction_block"

_capability_cache: dict[str, bool] = {}


def compaction_block_of(message: Message) -> dict | None:
    """Return the signed compaction block carried by ``message``, if any."""
    block = (message.metadata or {}).get(COMPACTION_BLOCK_KEY)
    return block if isinstance(block, dict) else None


def conversation_has_compaction_block(messages: list[Message]) -> bool:
    return any(compaction_block_of(m) for m in messages)


def _without_key(error: Exception) -> str:
    # Lazy: credential_errors imports httpx, which startup must not load.
    from ...llm.credential_errors import without_sent_key

    return without_sent_key(str(error), "anthropic", error)


def _client() -> "Anthropic | None":
    from ...llm import llm_anthropic

    # Direct client only: the gptme gateway path must not be enabled until the
    # gateway is verified to forward the beta header and compaction parameter.
    client = llm_anthropic.get_client()
    return None if llm_anthropic._is_proxy else client


def anthropic_compaction_supported(model: str) -> bool:
    """Capability-gate native compaction on the Models API.

    Any lookup failure returns False so callers fall back to the generic
    checkpoint; capability data is cached per model id.
    """
    client = _client()
    if client is None:
        return False
    cached = _capability_cache.get(model)
    if cached is not None:
        return cached
    try:
        info = client.beta.models.retrieve(model)
        supported = bool(
            info.capabilities is not None
            and info.capabilities.compaction is not None
            and info.capabilities.compaction.supported
            and info.capabilities.compaction.summarize.supported
        )
    except Exception as e:
        reason = _without_key(e)
        logger.debug("Compaction capability lookup failed for %s: %s", model, reason)
        supported = False
    _capability_cache[model] = supported
    return supported


def _int_token(value: object) -> int | None:
    """Return a provider token count, ignoring mocked or malformed values."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _compaction_usage(usage: object) -> object | None:
    """Return usage with the billed token totals from ``usage.iterations``.

    Compaction responses report zero top-level ``input_tokens``/``output_tokens``;
    the billed counts live in ``iterations`` and must be summed. Fall back to the
    top-level fields when the provider does not send iterations. Return None when
    the object has no usable integer token fields (e.g. an unconfigured mock).
    """
    iterations = getattr(usage, "iterations", None)
    if iterations is not None:
        try:
            iteration_list = list(iterations)
        except TypeError:
            iteration_list = []
        if iteration_list:
            totals = dict.fromkeys(_USAGE_FIELDS, 0)
            found = False
            for iteration in iteration_list:
                for field in _USAGE_FIELDS:
                    value = _int_token(getattr(iteration, field, None))
                    if value is not None:
                        totals[field] += value
                        found = True
            if found:
                return SimpleNamespace(**totals)

    if usage is None:
        return None
    values = {field: _int_token(getattr(usage, field, None)) for field in _USAGE_FIELDS}
    if not any(value is not None for value in values.values()):
        return None
    return SimpleNamespace(**values)


def _merge_usage_metadata(
    target: MessageMetadata, extra: MessageMetadata | None
) -> None:
    """Add one attempt's usage/cost to another attempt's message metadata."""
    if not extra:
        return
    usage = extra.get("usage")
    if isinstance(usage, dict):
        merged: dict[str, int] = {
            key: value
            for key, value in (target.get("usage") or {}).items()
            if isinstance(value, int)
        }
        for key in (
            "input_tokens",
            "output_tokens",
            "cache_creation_tokens",
            "cache_read_tokens",
        ):
            value = usage.get(key)
            if isinstance(value, int):
                merged[key] = merged.get(key, 0) + value
        target["usage"] = cast(UsageData, merged)
    cost = extra.get("cost")
    if isinstance(cost, int | float):
        target["cost"] = target.get("cost", 0.0) + cost


def _request_settings(model: str, tools: "list[ToolSpec] | None") -> dict[str, Any]:
    """The thinking, effort and speed settings a normal turn sends.

    They are part of what the prompt cache is keyed on. A legacy thinking
    budget is left out: it doesn't fit in the summary's ``max_tokens``.
    """
    from ...llm import llm_anthropic
    from ...llm.models import get_model

    use_thinking = llm_anthropic._should_use_thinking(
        get_model(f"anthropic/{model}"), tools
    )
    thinking = llm_anthropic._build_thinking_param(model, use_thinking, 0)
    settings: dict[str, Any] = dict(llm_anthropic._fast_mode_kwargs())
    if thinking is not None and thinking["type"] == "enabled":
        return settings
    settings.update(llm_anthropic._output_config_kwargs(use_thinking=use_thinking))
    if thinking is not None:
        settings["thinking"] = thinking
    return settings


def anthropic_native_compact(
    prefix_msgs: list[Message],
    model: str,
    instructions: str | None = None,
    tools: "list[ToolSpec] | None" = None,
) -> Message | None:
    """Compact ``prefix_msgs`` via the provider and return the block message.

    ``tools`` are the native tools of the conversation's normal turns. They come
    first in the provider's prompt, so a request without them can't reuse the
    prompt cache, and models with preserved thinking may refuse it.

    Returns the synthetic assistant message carrying the signed compaction
    block, or None when the provider is unavailable, the request fails, or the
    response carries no usable signed block. Callers fall back to the generic
    checkpoint path on None.
    """
    from ...llm import llm_anthropic

    client = _client()
    if client is None:
        return None

    # Deferred: importing anthropic costs ~0.5 s and tool discovery imports
    # this module on every gptme start, whichever provider is in use.
    from anthropic._types import omit

    # Reuse the provider's message conversion so the summarized prefix is the
    # exact provider-visible shape (system extraction, files, tool formats).
    # Conversion happens inside the try so any conversion failure falls back
    # to the generic checkpoint path instead of raising out of the caller.
    try:
        messages_dicts, system_messages, tools_dict = (
            llm_anthropic._prepare_messages_for_api(prefix_msgs, tools, model)
        )
        settings = _request_settings(model, tools)
    except Exception as e:
        logger.warning("Anthropic native compaction conversion failed: %s", e)
        return None

    compaction_param: BetaCompactionConfigParam = {"type": "summarize"}
    if instructions and instructions.strip():
        # The provider uses these instead of its own summary prompt, not in
        # addition to it, so send a complete prompt.
        from .resume import build_checkpoint_prompt

        compaction_param["instructions"] = (
            build_checkpoint_prompt(instructions)
            + "\n\nDo not call tools; respond with the checkpoint text only."
        )

    def create(max_tokens: int) -> Any:
        return client.beta.messages.create(
            model=model,
            messages=cast("list[BetaMessageParam]", messages_dicts),
            system=system_messages or omit,
            tools=cast("list[BetaToolUnionParam]", tools_dict) if tools_dict else omit,
            max_tokens=max_tokens,
            betas=[COMPACT_BETA],
            compaction=compaction_param,
            **settings,
        )

    usage_parts: list[MessageMetadata] = []

    def record_usage(response: Any, success: bool) -> None:
        compact_usage = _compaction_usage(getattr(response, "usage", None))
        if compact_usage is None:
            return
        usage_metadata = llm_anthropic._record_usage(
            cast("_UsageMetrics", compact_usage), model, success=success
        )
        if usage_metadata:
            usage_parts.append(usage_metadata)

    try:
        response = create(COMPACT_MAX_TOKENS)
    except Exception as e:
        reason = _without_key(e)
        logger.warning("Anthropic native compaction request failed: %s", reason)
        return None

    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason in _TRUNCATED_STOP_REASONS:
        # The cut-off request was billed even though its summary is unusable.
        record_usage(response, success=False)
        logger.warning(
            "Anthropic native compaction was cut off (stop_reason=%s at "
            "max_tokens=%d); retrying once with max_tokens=%d",
            stop_reason,
            COMPACT_MAX_TOKENS,
            COMPACT_RETRY_MAX_TOKENS,
        )
        try:
            response = create(COMPACT_RETRY_MAX_TOKENS)
        except Exception as e:
            reason = _without_key(e)
            logger.warning("Anthropic native compaction retry failed: %s", reason)
            return None
        stop_reason = getattr(response, "stop_reason", None)

    record_usage(response, success=stop_reason not in _TRUNCATED_STOP_REASONS)

    block = next(
        (b for b in response.content if getattr(b, "type", None) == "compaction"),
        None,
    )
    signature = getattr(block, "signature", None) if block is not None else None
    if block is None or not signature:
        if stop_reason in _TRUNCATED_STOP_REASONS:
            logger.warning(
                "Anthropic native compaction was cut off (stop_reason=%s) and "
                "returned no signed block",
                stop_reason,
            )
        else:
            logger.warning("Anthropic native compaction returned no signed block")
        return None

    # Signed blocks must be replayed unchanged, including tool_changes and
    # provider fields unknown to this SDK version. Keep absent fields absent.
    block_dict = block.model_dump(mode="json", exclude_unset=True)
    summarized = len(messages_dicts)
    summary_text = getattr(block, "content", None) or ""
    body = (
        f"[Conversation compacted via Anthropic native compaction: "
        f"{summarized} messages summarized into a signed provider block.]\n\n"
        f"{summary_text}"
        if summary_text
        else f"[Conversation compacted via Anthropic native compaction: "
        f"{summarized} messages summarized into a signed provider block.]"
    )
    metadata = cast(MessageMetadata, {COMPACTION_BLOCK_KEY: block_dict})
    for usage_part in usage_parts:
        _merge_usage_metadata(metadata, usage_part)
    return Message(
        "assistant",
        body,
        metadata=cast(MessageMetadata, metadata),
    )
