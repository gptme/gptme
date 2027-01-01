"""
Telemetry integration for gptme performance monitoring.

This module provides tracing and metrics collection to measure:
- Parsing speeds
- Server tokens/second
- Tool execution times
- LLM response times

Heavy OpenTelemetry imports are lazy-loaded from _telemetry module.
"""

import functools
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    from .lessons.skill_events import SkillEvent
    from .llm.models import ModelMeta

from .util._telemetry import (
    clear_conversation_context,
    enrich_span_with_context,
    enrich_span_with_llm_metrics,
    get_conversation_context,
    get_telemetry_objects,
    set_conversation_context,
)
from .util._telemetry import init_telemetry as _init
from .util._telemetry import is_telemetry_enabled as _is_enabled
from .util._telemetry import shutdown_telemetry as _shutdown
from .util.install import get_extras_install_command

# Re-export conversation context functions for use by other modules
__all__ = [
    "set_conversation_context",
    "get_conversation_context",
    "clear_conversation_context",
    "is_telemetry_enabled",
    "init_telemetry",
    "shutdown_telemetry",
    "trace_function",
    "record_tokens",
    "record_request_duration",
    "record_tool_call",
    "record_hook_call",
    "record_conversation_change",
    "record_llm_request",
    "record_skill_event",
    "measure_tokens_per_second",
]

logger = logging.getLogger(__name__)

# Successful catalogs are cached by the provider. Failed requests are not;
# avoid retrying them for every cost calculation after an endpoint timeout.
_openrouter_pricing_retry_after = 0.0
_OPENROUTER_PRICING_RETRY_SECONDS = 60.0

# Type variable for generic function decoration
F = TypeVar("F", bound=Callable[..., Any])


def is_telemetry_enabled() -> bool:
    """Check if telemetry is enabled."""
    return _is_enabled()


def init_telemetry(
    service_name: str = "gptme",
    enable_flask_instrumentation: bool = True,
    enable_requests_instrumentation: bool = True,
    enable_openai_instrumentation: bool = True,
    enable_anthropic_instrumentation: bool = True,
    agent_name: str | None = None,
    interactive: bool | None = None,
) -> None:
    """Initialize OpenTelemetry tracing and metrics.

    Args:
        service_name: Name of the service for telemetry
        enable_flask_instrumentation: Whether to auto-instrument Flask
        enable_requests_instrumentation: Whether to auto-instrument requests library
        enable_openai_instrumentation: Whether to auto-instrument OpenAI
        enable_anthropic_instrumentation: Whether to auto-instrument Anthropic
        agent_name: Name of the agent (from gptme.toml [agent].name)
        interactive: Whether running in interactive mode (None = unknown, False = autonomous)
    """
    try:
        _init(
            service_name=service_name,
            enable_flask_instrumentation=enable_flask_instrumentation,
            enable_requests_instrumentation=enable_requests_instrumentation,
            enable_openai_instrumentation=enable_openai_instrumentation,
            enable_anthropic_instrumentation=enable_anthropic_instrumentation,
            agent_name=agent_name,
            interactive=interactive,
        )
    except ImportError:
        logger.warning(
            "Telemetry dependencies not available. Install with: %s",
            get_extras_install_command("telemetry"),
        )


def shutdown_telemetry() -> None:
    """Shutdown telemetry providers."""
    try:
        _shutdown()
    except ImportError:
        pass


def trace_function(
    name: str | None = None, attributes: dict[str, Any] | None = None
) -> Callable[[F], F]:
    """Decorator to trace function execution."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not is_telemetry_enabled():
                return func(*args, **kwargs)

            telemetry_objects = get_telemetry_objects()
            tracer = telemetry_objects["tracer"]

            if tracer is None:
                return func(*args, **kwargs)

            span_name = name or f"{func.__module__}.{func.__name__}"

            with tracer.start_as_current_span(span_name) as span:
                # Add conversation context to all spans
                enrich_span_with_context(span)

                if attributes:
                    for key, value in attributes.items():
                        span.set_attribute(key, value)

                # Add function info
                span.set_attribute("function.name", func.__name__)
                span.set_attribute("function.module", func.__module__)

                try:
                    result = func(*args, **kwargs)
                    span.set_attribute("function.result.success", True)
                    return result
                except Exception as e:
                    span.set_attribute("function.result.success", False)
                    span.set_attribute("function.error.type", type(e).__name__)
                    span.set_attribute("function.error.message", str(e))
                    raise

        return cast(F, wrapper)

    return decorator


def record_tokens(count: int, token_type: str = "total") -> None:
    """Record token count metric."""
    if not is_telemetry_enabled():
        return

    telemetry_objects = get_telemetry_objects()
    token_counter = telemetry_objects["token_counter"]

    if token_counter is not None:
        token_counter.add(count, {"token_type": token_type})


def record_skill_event(event: "SkillEvent") -> None:
    """Export persisted lifecycle evidence with a fixed metric-label allowlist.

    Costs cover the inclusive admission-to-terminal session window. Overlapping
    invocations can overlap in cost; this is not exclusive per-skill billing.
    Missing or reset accounting is unknown, never a fabricated zero.
    """
    if not is_telemetry_enabled():
        return
    objects = get_telemetry_objects()
    attributes = {"skill_name": event.skill_name, "surface": event.surface}
    if event.phase == "started":
        if counter := objects["skill_invocation_counter"]:
            counter.add(1, attributes)
    elif event.phase in {"completed", "failed", "abandoned"}:
        if counter := objects["skill_completion_counter"]:
            counter.add(
                1,
                {
                    **attributes,
                    "status": event.phase,
                    "usage_available": event.usage is not None,
                },
            )
        if (
            histogram := objects["skill_duration_histogram"]
        ) is not None and event.duration_seconds is not None:
            histogram.record(event.duration_seconds, attributes)
        if event.usage is not None:
            if counter := objects["skill_token_counter"]:
                for token_type in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_tokens",
                    "cache_creation_tokens",
                ):
                    counter.add(
                        event.usage[token_type],
                        {**attributes, "token_type": token_type},
                    )
            if counter := objects["skill_cost_counter"]:
                counter.add(event.usage["cost_usd"], attributes)


def record_request_duration(
    duration: float, endpoint: str, method: str = "GET"
) -> None:
    """Record request duration metric."""
    if not is_telemetry_enabled():
        return

    telemetry_objects = get_telemetry_objects()
    request_histogram = telemetry_objects["request_histogram"]

    if request_histogram is not None:
        request_histogram.record(duration, {"endpoint": endpoint, "method": method})


def record_tool_call(
    tool_name: str,
    duration: float | None = None,
    success: bool = True,
    error_type: str | None = None,
    error_message: str | None = None,
    tool_format: str | None = None,
) -> None:
    """Record tool call metrics with span for Jaeger analysis."""
    if not is_telemetry_enabled():
        return

    telemetry_objects = get_telemetry_objects()
    tool_counter = telemetry_objects["tool_counter"]
    tool_duration_histogram = telemetry_objects["tool_duration_histogram"]
    tracer = telemetry_objects["tracer"]

    # Create a span for this tool call
    if tracer is not None:
        with tracer.start_as_current_span(f"tool.{tool_name}") as span:
            enrich_span_with_context(span)
            span.set_attribute("tool.name", tool_name)
            span.set_attribute("tool.success", success)
            if tool_format:
                span.set_attribute("tool.format", tool_format)
            if duration is not None:
                span.set_attribute("tool.duration_seconds", duration)
            if error_type:
                span.set_attribute("tool.error.type", error_type)
            if error_message:
                span.set_attribute("tool.error.message", error_message[:200])

            # Add span events
            if success:
                span.add_event("tool_completed", attributes={"tool": tool_name})
            else:
                span.add_event(
                    "tool_failed",
                    attributes={
                        "tool": tool_name,
                        "error_type": error_type or "unknown",
                    },
                )

    if tool_counter is None:
        return

    attributes = {"tool_name": tool_name, "success": str(success).lower()}

    if tool_format:
        attributes["tool_format"] = tool_format
    if error_type:
        from .util._telemetry_privacy import error_type_label

        attributes["error_type"] = error_type_label(error_type)
    # Freeform messages never belong in metric labels, even with trace opt-in:
    # each distinct message would create a new time series.

    tool_counter.add(1, attributes)

    if duration is not None and tool_duration_histogram is not None:
        tool_duration_histogram.record(duration, attributes)


def record_hook_call(
    hook_name: str,
    hook_type: str,
    async_mode: bool,
    duration: float,
    success: bool = True,
    error_type: str | None = None,
    error_message: str | None = None,
    start_time_ns: int | None = None,
) -> None:
    """Record hook execution spans for Jaeger analysis."""
    if not is_telemetry_enabled():
        return

    telemetry_objects = get_telemetry_objects()
    tracer = telemetry_objects["tracer"]

    if tracer is None:
        return

    span_kwargs: dict[str, Any] = {}
    if start_time_ns is not None:
        span_kwargs["start_time"] = start_time_ns

    span = tracer.start_span(f"hook.{hook_type}.{hook_name}", **span_kwargs)
    try:
        enrich_span_with_context(span)
        span.set_attribute("hook.name", hook_name)
        span.set_attribute("hook.type", hook_type)
        span.set_attribute("hook.async_mode", async_mode)
        span.set_attribute("hook.success", success)
        span.set_attribute("hook.duration_seconds", duration)
        if error_type:
            span.set_attribute("hook.error.type", error_type)
        if error_message:
            span.set_attribute("hook.error.message", error_message[:200])

        if success:
            span.add_event(
                "hook_completed",
                attributes={"hook": hook_name, "hook_type": hook_type},
            )
        else:
            span.add_event(
                "hook_failed",
                attributes={
                    "hook": hook_name,
                    "hook_type": hook_type,
                    "error_type": error_type or "unknown",
                },
            )
    finally:
        if start_time_ns is None:
            span.end()
        else:
            span.end(end_time=start_time_ns + int(duration * 1_000_000_000))


def record_conversation_change(delta: int) -> None:
    """Record change in active conversations (+1 for new, -1 for ended)."""
    if not is_telemetry_enabled():
        return

    telemetry_objects = get_telemetry_objects()
    active_conversations_gauge = telemetry_objects["active_conversations_gauge"]

    if active_conversations_gauge is not None:
        active_conversations_gauge.add(delta)


# Anthropic, OpenAI (GPT-5.6 and later, default 30-minute lifetime) and Gemini 4
# charge this multiple of the input price for tokens written to the prompt cache.
# Elsewhere written tokens cost the same as other input.
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching#pricing
# https://developers.openai.com/api/docs/guides/prompt-caching
_CACHE_WRITE_RATE = 1.25

# https://ai.google.dev/gemini-api/docs/caching#gemini-4-caching-pricing-changes
_GEMINI_CACHE_WRITES_BILLED_FROM = datetime(2027, 1, 12, tzinfo=timezone.utc)
_GEMINI_CACHE_MIN_TOKENS = 4096


def _gemini_charges_for_cache_writes(name: str) -> bool:
    return (
        name.startswith("gemini-4-")
        and datetime.now(timezone.utc) >= _GEMINI_CACHE_WRITES_BILLED_FROM
    )


def _cache_write_rate(meta: "ModelMeta") -> float:
    """What a token written to the cache costs, as a multiple of the input price."""
    name = meta.model.rsplit("/", 1)[-1]
    # Azure names often lack the dot: `gpt-52` is GPT-5.2, only 10-29 are two digits.
    gpt = re.match(r"gpt-([12]\d|\d)\.?(\d+)?", name)
    if (
        meta.provider == "anthropic"
        or name.startswith("claude-")
        or (gpt and (int(gpt[1]), int(gpt[2] or 0)) >= (5, 6))
        or _gemini_charges_for_cache_writes(name)
    ):
        return _CACHE_WRITE_RATE
    return 1.0


def _gemini_bills_unreported_writes(meta: "ModelMeta", prompt_tokens: int) -> bool:
    return (
        meta.provider == "gemini"
        and prompt_tokens >= _GEMINI_CACHE_MIN_TOKENS
        and _gemini_charges_for_cache_writes(meta.model)
    )


def _calculate_llm_cost(
    provider: str,
    model: str,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cache_creation_tokens: int | None = None,
    cache_read_tokens: int | None = None,
) -> float:
    """Calculate the cost of an LLM request."""
    from .llm.models import (  # lazy — breaks telemetry → llm circular dep
        PROVIDER_ALIASES,
        PROVIDERS,
        get_model,
    )

    # ``model`` may already carry a routing prefix (e.g.
    # "openrouter/z-ai/glm-5.3-flash", where ``provider`` is the underlying
    # vendor "z-ai") or be a bare catalog id ("z-ai/glm-5.3-flash" with
    # ``provider`` "openrouter"). Only add the provider prefix when the model
    # does not already start with a known provider namespace.
    model_prefix = model.split("/", 1)[0] if "/" in model else ""
    if (
        model_prefix == provider
        or model_prefix in PROVIDERS
        or model_prefix in PROVIDER_ALIASES
    ):
        lookup_model = model
    else:
        lookup_model = f"{provider}/{model}"
    meta = get_model(lookup_model)
    if meta is None:
        return 0.0

    if meta.pricing_type == "subscription":
        return 0.0

    global _openrouter_pricing_retry_after
    if (
        meta.provider == "openrouter"
        and time.monotonic() >= _openrouter_pricing_retry_after
    ):
        # Static metadata deliberately wins in get_model() for capabilities and
        # startup performance. Cost accounting needs the cached catalog prices,
        # including tiers, even when that lookup returned a static model.
        from .llm import get_available_models

        catalog_id = meta.model.split("@", 1)[0]
        try:
            catalog = get_available_models("openrouter")
            meta = next((m for m in catalog if m.model == catalog_id), meta)
        except Exception as exc:
            _openrouter_pricing_retry_after = (
                time.monotonic() + _OPENROUTER_PRICING_RETRY_SECONDS
            )
            logger.debug("OpenRouter pricing unavailable for %s: %s", catalog_id, exc)

    # Long-context tiers key off the whole prompt, cached tokens included.
    prompt_tokens = (
        (input_tokens or 0) + (cache_creation_tokens or 0) + (cache_read_tokens or 0)
    )
    tier_input, tier_output, tier_cache_read = meta.effective_prices(prompt_tokens)
    price_in = (tier_input or 0.0) / 1e6
    price_out = (tier_output or 0.0) / 1e6
    cost = (input_tokens or 0) * price_in + (output_tokens or 0) * price_out

    # Default to half-price reads for priced models, including custom providers.
    price_cache_read = 0.5 * price_in
    if meta.provider == "anthropic":
        price_cache_read = 0.1 * price_in
    written_tokens = cache_creation_tokens or 0
    caching_cost = _cache_write_rate(meta) * price_in * written_tokens
    if not written_tokens and _gemini_bills_unreported_writes(meta, prompt_tokens):
        # Gemini itself does not report what it wrote. By default it writes whatever
        # was not read from the cache, so this estimate is at most a little high.
        caching_cost = (_CACHE_WRITE_RATE - 1) * price_in * (input_tokens or 0)

    # Zero is a known free cache read, not an absent catalog/model rate.
    if tier_cache_read is not None:
        price_cache_read = tier_cache_read / 1e6
    caching_cost += price_cache_read * (cache_read_tokens or 0)

    return cost + caching_cost


def record_llm_request(
    provider: str,
    model: str,
    success: bool = True,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cache_creation_tokens: int | None = None,
    cache_read_tokens: int | None = None,
    total_tokens: int | None = None,
    cost: float | None = None,
) -> None:
    """Record LLM API request metrics with optional token usage.

    ``cost`` is a provider-billed amount; when omitted it is estimated from
    the model catalog.

    Creates a span with cost and cache metrics for Jaeger analysis,
    and records metrics for Prometheus/Grafana dashboards.
    """
    logger.debug(
        f"Recording LLM request: provider={provider}, model={model}, success={success}"
    )
    total_in = (
        (input_tokens or 0) + (cache_read_tokens or 0) + (cache_creation_tokens or 0)
    )
    total_out = output_tokens or 0
    logger.debug(
        f"tokens in:  {input_tokens}"
        + (
            f" + {cache_creation_tokens} cache create ({100 * (cache_creation_tokens or 0) / (total_in):.1f}%)"
            if cache_creation_tokens
            else ""
        )
        + (
            f" + {cache_read_tokens} cache read ({100 * (cache_read_tokens or 0) / (total_in):.1f}%)"
            if cache_read_tokens
            else ""
        )
    )
    logger.debug(f"tokens out: {output_tokens}")

    if total_tokens:
        diff_pct = abs(total_tokens - (total_in + total_out)) / total_tokens
        if diff_pct > 0.01:  # Suppress if <1% discrepancy (normal for providers)
            # For developers: a provider reports usage in a way we don't handle.
            logger.debug(
                f"Total tokens {total_tokens} ({diff_pct:.1%} diff) does not match sum of parts {total_in + total_out}, this is an implementation issue."
            )

    if cost is None:
        cost = _calculate_llm_cost(
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_tokens=cache_creation_tokens,
            cache_read_tokens=cache_read_tokens,
        )
    logger.debug(f"LLM request cost: ${cost:.6f}")

    # Record to CostTracker for session-level aggregation
    from time import time

    from .util.cost_tracker import CostEntry, CostTracker

    CostTracker.record(
        CostEntry(
            timestamp=time(),
            model=model,
            input_tokens=input_tokens or 0,
            output_tokens=output_tokens or 0,
            cache_read_tokens=cache_read_tokens or 0,
            cache_creation_tokens=cache_creation_tokens or 0,
            cost=cost,
        )
    )

    # Detect poor cost effectiveness patterns
    if cache_creation_tokens and cache_read_tokens:
        hit_rate = cache_read_tokens / total_in
        if hit_rate < 0.5 and total_in > 20000:
            logger.warning(
                f"Costly usage patterns detected: large request with low cache hit rate: {hit_rate:.1%} (uncached: {input_tokens}t, create: {cache_creation_tokens}t, read: {cache_read_tokens}t)"
            )

    if not is_telemetry_enabled():
        return

    telemetry_objects = get_telemetry_objects()
    llm_request_counter = telemetry_objects["llm_request_counter"]
    tracer = telemetry_objects["tracer"]

    # Create a span for this LLM request for Jaeger analysis
    if tracer is not None:
        with tracer.start_as_current_span("llm_request") as span:
            # Add conversation context
            enrich_span_with_context(span)

            # Add basic attributes
            span.set_attribute("llm.provider", provider)
            span.set_attribute("llm.model", model)
            span.set_attribute("llm.success", success)

            # Add rich metrics for Jaeger analysis
            enrich_span_with_llm_metrics(
                span,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_creation_tokens=cache_creation_tokens,
                cache_read_tokens=cache_read_tokens,
                cost=cost,
            )

            # Add span event for request completion
            span.add_event(
                "llm_request_complete",
                attributes={
                    "provider": provider,
                    "model": model,
                    "success": str(success),
                    "cost_usd": f"{cost:.6f}" if cost else "0",
                },
            )

    if llm_request_counter is None:
        return

    attributes = {
        "provider": provider,
        "model": model,
        "success": str(success).lower(),
    }

    # Token counts and cost are values, not dimensions: they go to counters below
    # (labels with unbounded numeric values explode Prometheus series cardinality).
    llm_request_counter.add(1, attributes)

    if cost > 0 and (cost_counter := telemetry_objects.get("llm_cost_counter")):
        cost_counter.add(cost, {"provider": provider, "model": model})

    # Also record individual token metrics for existing dashboards/queries
    if input_tokens:
        record_tokens(input_tokens, "input")
    if output_tokens:
        record_tokens(output_tokens, "output")
    if cache_creation_tokens:
        record_tokens(cache_creation_tokens, "cache_creation")
    if cache_read_tokens:
        record_tokens(cache_read_tokens, "cache_read")
    if total_tokens:
        record_tokens(total_tokens, "total")


def measure_tokens_per_second(func: F) -> F:
    """Decorator to measure tokens per second for LLM operations."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not is_telemetry_enabled():
            return func(*args, **kwargs)

        telemetry_objects = get_telemetry_objects()
        tracer = telemetry_objects["tracer"]

        if tracer is None:
            return func(*args, **kwargs)

        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()

        # Try to extract token count from result
        # This is a heuristic and may need adjustment based on actual return types
        token_count = 0
        if hasattr(result, "usage") and hasattr(result.usage, "total_tokens"):
            token_count = result.usage.total_tokens
        elif isinstance(result, dict) and "usage" in result:
            token_count = result["usage"].get("total_tokens", 0)

        if token_count > 0:
            duration = end_time - start_time
            tokens_per_second = token_count / duration if duration > 0 else 0

            with tracer.start_as_current_span("llm_tokens_per_second") as span:
                span.set_attribute("tokens.count", token_count)
                span.set_attribute("tokens.duration_seconds", duration)
                span.set_attribute("tokens.per_second", tokens_per_second)

            record_tokens(token_count, "llm_response")

        return result

    return cast(F, wrapper)
