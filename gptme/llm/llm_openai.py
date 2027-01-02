from __future__ import annotations

import copy
import hashlib
import importlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from functools import lru_cache, wraps
from itertools import takewhile
from threading import Lock
from typing import TYPE_CHECKING, Any, NoReturn, cast
from urllib.parse import urlsplit

import requests

from ..config import Config, get_config
from ..constants import OPENAI_VERBOSITY, TEMPERATURE, TOP_P
from ..message import (
    DegenerationData,
    Message,
    MessageMetadata,
    UsageData,
    msgs2dicts,
)
from ..telemetry import _calculate_llm_cost, record_llm_request
from ..tools.base import truncate_tool_description
from ..tools.native_names import canonical_tool_name, native_tool_name
from ._degeneration import (
    _DEGEN_WITHHOLD_MAX,
    _ENV_DEGEN_RETRY,
    DegenerationDetected,
    _degeneration_retry_enabled,
    _degeneration_threshold,
    _RepetitionDetector,
)
from .constants import (
    _MIN_RESPONSE_TOKENS,
    OLLAMA_DEFAULT_BASE_URL,
    OPENROUTER_APP_HEADERS,
    parse_api_timeout,
)
from .empty_response import EmptyResponseError
from .models import (
    OPENAI_COMPAT_PROVIDERS,
    CustomProvider,
    ModelMeta,
    PriceTier,
    Provider,
    infer_supports_mid_system,
    is_custom_provider,
)
from .models.effort import is_kimi_k3, kimi_k3_effort_levels
from .openai_responses import (
    ContentPart,
    MessageContent,
    MessageDict,
    ResponsesStreamError,
    ToolCall,
    ToolCallFunction,
    _content_to_responses_input,  # noqa: F401
    _extract_usage_token_counts,
    _is_empty_message,
    _keep_calls_outside_fences,
    _messages_dicts_to_responses_input,
    _obj_get,
    _ResponseFunctionCall,
    _stream_responses_events,
    _tool_spec_to_responses_tool,
    clamp_responses_instructions,
    served_model_from,
    text_tool_format_note,
)
from .provider_plugins import is_plugin_provider
from .request_cancel import RequestAborted, owned_provider_client, request_aborted
from .request_limits import (
    bounded_attempts,
    bounded_client,
    request_budget_exhausted,
    reserve_request,
    strict_request_bounds_active,
)
from .responses_phase import ResponsesPhaseCapture, replay_responses_output
from .responses_reasoning import ReasoningCapture, with_reasoning, without_reasoning
from .retry_abort import backoff_wait, current_generation
from .retry_policy import (
    DEFAULT_BASE_DELAY,
    SDK_MAX_RETRIES,
    get_max_retries,
    is_quota_exhausted,
    outlasts_retries,
    retry_delay_for_error,
)
from .sent_keys import record_sent_key
from .subagent_deadline import (
    remaining_subagent_timeout,
    subagent_request_timeout,
)
from .utils import (
    ThinkDelimiterSanitizer,
    apply_cache_control,
    encodable,
    extract_tool_uses_from_assistant_message,
    parameters2dict,
    process_image_file,
    sanitize_think_delimiters,
)

if TYPE_CHECKING:
    # noreorder
    from openai import NotGiven, OpenAI  # fmt: skip
    from openai.types.chat import ChatCompletionToolParam  # fmt: skip

    from ..tools import ToolSpec  # fmt: skip


class _UnsetTimeout:
    """Sentinel for "no explicit timeout", without importing the openai SDK.

    Translated to ``openai.NOT_GIVEN`` when the real client is constructed.
    """


_UNSET_TIMEOUT = _UnsetTimeout()


def settle_httpx2_import() -> None:
    """Wait for any in-flight ``httpx2`` import before the OpenAI SDK reads it.

    openai's ``_loaded_httpx2()`` takes ``sys.modules["httpx2"]`` without
    waiting. While another thread (the Anthropic SDK, auto-naming) is still
    importing httpx2, the SDK sees a partially initialized module and raises
    ``AttributeError: ... has no attribute 'Client'``. A real import blocks on
    the module lock until initialization finishes.
    """
    try:
        import httpx2  # noqa: F401
    except ImportError:
        pass


class _LazyClient:
    """Records client parameters; constructs the real SDK client on first use.

    Importing the openai SDK takes ~1s. ``init()`` runs at startup for every
    session to fail fast on missing keys, but command-only invocations (e.g.
    ``gptme '/exit'``) never make an LLM call — deferring construction to the
    first attribute access keeps the SDK import off the startup path.
    """

    def __init__(self, cls_name: str, kwargs: dict[str, Any]):
        self._cls_name = cls_name
        self._kwargs = kwargs
        self._client: Any = None

    def _materialize(self) -> Any:
        if self._client is None:
            settle_httpx2_import()
            import openai

            kwargs = dict(self._kwargs)
            if isinstance(kwargs.get("timeout"), _UnsetTimeout):
                kwargs["timeout"] = openai.NOT_GIVEN
            self._client = getattr(openai, self._cls_name)(**kwargs)
        return self._client

    def __getattr__(self, name: str) -> Any:
        return getattr(self._materialize(), name)


def _lazy_client_factory(cls_name: str):
    """Return an ``OpenAI``/``AzureOpenAI``-like constructor that defers SDK import."""

    def factory(**kwargs: Any) -> OpenAI:
        kwargs.setdefault("max_retries", SDK_MAX_RETRIES)
        return cast("OpenAI", _LazyClient(cls_name, kwargs))

    return factory


# Explicit endpoint for openai/ so the SDK never falls back to OPENAI_BASE_URL.
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"

# Dictionary to store clients for each provider (includes custom providers)
clients: dict[Provider, OpenAI] = {}
logger = logging.getLogger(__name__)

__all__ = [
    "ContentPart",
    "MessageContent",
]


def _get_provider_api_key(config: Config, provider: Provider, env_var: str) -> str:
    """Resolve a provider key from env/config first, then credentials.toml."""
    from ..credentials import get_stored_api_key, missing_key_error

    api_key = config.get_env(env_var) or get_stored_api_key(str(provider))
    if api_key:
        return api_key
    raise missing_key_error(
        env_var,
        f"Environment variable {env_var} not set in env/config or credentials.toml",
        str(provider),
    )


# OPENROUTER_APP_HEADERS canonical definition is in gptme.llm.constants;
# re-exported here for backward compatibility with existing
# `from gptme.llm.llm_openai import OPENROUTER_APP_HEADERS` imports.


def _get_temperature(
    provider: Provider,
    model_meta: ModelMeta | None = None,
    temperature: float | None = None,
) -> float:
    """Return the temperature for a given provider/model.

    Moonshot/Kimi models require temperature=1. K3 is marked as a reasoner, so
    callers omit this fixed parameter rather than invoking this helper. OpenAI
    GPT-5 class models require temperature=1. All others use the caller value
    or global default.
    """
    if provider == "moonshot":
        return 1.0
    if model_meta is not None and "gpt-5" in model_meta.model:
        return 1.0
    return temperature if temperature is not None else TEMPERATURE


def _get_top_p(
    provider: Provider,
    model_meta: ModelMeta | None = None,
    top_p: float | None = None,
) -> float | None:
    """Return the top_p for a given provider.

    Moonshot/Kimi models require top_p=0.95. K3 is marked as a reasoner, so
    callers omit this fixed parameter rather than invoking this helper. All
    others use the caller value or global default. Returns None for models
    that don't support top_p.
    """
    if model_meta is not None and "gpt-5" in model_meta.model:
        return None
    if provider == "moonshot":
        return 0.95
    return top_p if top_p is not None else TOP_P


def _parse_provider_list(value: str | None) -> list[str]:
    """Split a comma-separated OpenRouter provider list, dropping blanks.

    Provider IDs are lowercased: OpenRouter expects lowercase IDs
    (e.g. "together", not "Together"), so we normalise at parse time
    regardless of whether the value came from a @-suffix or the
    OPENROUTER_PROVIDER_ORDER env var.
    """
    if not value:
        return []
    return [part.strip().lower() for part in value.split(",") if part.strip()]


def _make_resolved_model(model: str, openrouter_provider: str) -> str | None:
    """Build resolved model ID with the actual OpenRouter subprovider.

    Returns None when the resolved provider matches the one already in the
    model string (i.e. no new information to add), including when the user
    explicitly pinned a provider suffix that names the same provider.
    """
    provider_slug = openrouter_provider.lower().replace(" ", "-")
    base = model.split("@")[0] if "@" in model else model
    if "@" in model:
        # OpenRouter's response header uses display names ("Moonshot AI")
        # while model suffixes use IDs ("moonshotai"). Compare both their
        # slug and compact forms, while retaining the documented stem match.
        # A multi-pin (``@a,b``) matches when the serving provider is any
        # entry of the list.  For a single pin, a match means "no new info"
        # and we return None.  For a multi-provider allowlist (``@a,b``), even
        # a match is informative — the caller doesn't know *which* entry
        # served the request — so we fall through and return the resolved form.
        suffixes = _parse_provider_list(model.split("@", 1)[1].lower())
        compact_slug = provider_slug.replace("-", "")
        for user_suffix in suffixes:
            compact_suffix = user_suffix.replace("-", "")
            if (
                provider_slug == user_suffix
                or provider_slug.startswith(user_suffix + "-")
                or compact_slug == compact_suffix
            ):
                if len(suffixes) == 1:
                    return None
                # Multi-entry allowlist: record which provider actually ran.
                break
    resolved = f"{base}@{provider_slug}"
    if resolved == model:
        return None
    return resolved


def _openrouter_provider_from(obj: Any) -> str | None:
    """Return the serving provider OpenRouter reports in a response body.

    OpenRouter includes a top-level ``provider`` field (e.g. ``"Together"``) in
    chat completion responses and in every streaming chunk. The
    ``x-openrouter-provider`` response header carries the same information, but
    OpenAI-compatible proxies in front of OpenRouter often forward only the body,
    so this is the fallback when the header is absent. The OpenAI SDK keeps
    unknown response fields in ``model_extra``.
    """
    extra = getattr(obj, "model_extra", None)
    value = extra.get("provider") if isinstance(extra, dict) else None
    if value is None:
        value = getattr(obj, "provider", None)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _reported_cost(usage: Any) -> float | None:
    """Return the provider-billed USD cost in ``usage.cost``, if valid.

    With BYOK, OpenRouter's ``cost`` is only its own fee; the upstream spend
    is billed elsewhere, so the catalog estimate is the better figure.
    """
    if _obj_get(usage, "is_byok", False) is True:
        return None
    value = _obj_get(usage, "cost", None)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _record_usage(
    usage,
    model: str,
    resolved_model: str | None = None,
    reasoning_effort: str | None = None,
    served_model: str | None = None,
    success: bool = True,
) -> MessageMetadata | None:
    """Record usage metrics as telemetry and return MessageMetadata.

    ``success`` is False for a response that ended incomplete (e.g. hit the
    output token limit) or arrived empty: its usage and cost still count, but it is not
    recorded as a completed generation.

    ``reasoning_effort`` is the effective level applied to the request (from
    ``GPTME_THINKING_EFFORT``); it is stamped on the metadata so session logs
    record how much reasoning was requested, not just how many tokens came back.

    ``served_model`` is the model id exactly as the provider reported it in its
    response (``response.model`` / ``chunk.model``); stamped whenever non-empty,
    even when it equals the requested model.
    """
    if not usage:
        if resolved_model or reasoning_effort or served_model:
            bare: MessageMetadata = {"model": model}
            if resolved_model:
                bare["resolved_model"] = resolved_model
            if served_model:
                bare["served_model"] = served_model
            if reasoning_effort:
                bare["reasoning_effort"] = reasoning_effort
            return bare
        return None

    counts = _extract_usage_token_counts(
        usage, hides_reasoning=model.startswith("gemini/")
    )
    input_tokens = counts.input_tokens
    output_tokens = counts.output_tokens
    cache_read_tokens = counts.cache_read_tokens
    cache_creation_tokens = counts.cache_creation_tokens
    total_tokens = counts.total_tokens

    # Determine the provider for telemetry
    # For OpenRouter models, detect the underlying provider from the model string
    # e.g., "openrouter/anthropic/claude-sonnet-4.5" -> "anthropic"
    # gptme cloud models embed the real backend (gptme/openai/gpt-5,
    # gptme/openrouter/...), so strip the gptme/ prefix before detecting.
    provider = "openai"
    detect = model.removeprefix("gptme/")
    if detect.startswith("openrouter/"):
        parts = detect.split("/")
        if len(parts) >= 2:
            # openrouter/anthropic/... -> anthropic
            provider = parts[1]
    elif detect.startswith("anthropic/"):
        provider = "anthropic"
    elif "/" in model and (
        is_custom_provider(prefix := model.split("/", 1)[0])
        or is_plugin_provider(prefix)
    ):
        provider = prefix

    # OpenRouter returns the billed amount when usage accounting is requested.
    # Prefer it over a catalog estimate, which cannot see the serving host's
    # rate. Other providers report no cost, and a proxy (gptme/...) may bill
    # differently from its upstream, so only trust a direct OpenRouter route.
    reported_cost = _reported_cost(usage) if model.startswith("openrouter/") else None

    # Record the LLM request with token usage
    record_llm_request(
        provider=provider,
        model=model,
        success=success,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_tokens=cache_creation_tokens,
        cache_read_tokens=cache_read_tokens,
        total_tokens=total_tokens,
        cost=reported_cost,
    )

    # Calculate cost for metadata
    if reported_cost is not None:
        cost = reported_cost
    else:
        cost = _calculate_llm_cost(
            provider=provider,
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
    if counts.reasoning_tokens is not None:
        usage_data["reasoning_tokens"] = counts.reasoning_tokens

    # Return MessageMetadata for attachment to Message
    metadata: MessageMetadata = {"model": model}
    if resolved_model:
        metadata["resolved_model"] = resolved_model
    if served_model:
        metadata["served_model"] = served_model
    if reasoning_effort:
        metadata["reasoning_effort"] = reasoning_effort
    if usage_data:
        metadata["usage"] = usage_data
    if reported_cost is not None:
        # A reported zero is a known free request, not a missing price.
        metadata["cost"] = reported_cost
        metadata["cost_source"] = "provider"
    elif cost > 0:
        metadata["cost"] = cost
    return metadata


# Models whose cut prompts were reported already, so that it is said once.
_cut_prompt_reported: set[str] = set()
# The most tokens each model's server has read at once.
_most_tokens_read: dict[str, int] = {}


def _warn_if_prompt_was_cut(
    usage: Any,
    provider: Provider,
    model: str,
    messages: list[Message],
    tools_dict: Any,
) -> None:
    """Say so when a local server read less than gptme's own instructions.

    Ollama cuts a prompt that exceeds its context window from the start, where the
    instructions are, and answers what is left without an error. Its default window is
    4096 tokens below 24 GB of VRAM; gptme's first message takes about 11000.

    llama.cpp drops the tool descriptions, also without an error, when the model's chat
    template has no place for them.
    """
    if provider != "local" and not is_custom_provider(provider):
        return
    read = _obj_get(usage, "prompt_tokens", None)
    if not isinstance(read, int) or read <= 0 or model in _cut_prompt_reported:
        return
    from ..util.tokens import len_tokens  # fmt: skip

    # Only what gptme wrote: the system messages before the conversation and the tool
    # descriptions. Later system messages are tool output, in any language, and the
    # server may count that very differently.
    leading = list(takewhile(lambda m: m.role == "system", messages))
    instructions = len_tokens(leading, model)
    tools = 0
    if tools_dict:
        tools = len_tokens(json.dumps(tools_dict, ensure_ascii=False), model)
        instructions += tools
    # Ollama counts the whole prompt on every turn, but a server may leave out what it
    # had cached. If it read enough before, its window is large enough.
    most_read = max(read, _most_tokens_read.get(model, 0))
    _most_tokens_read[model] = most_read
    # The server counts with its own tokenizer, so leave some room.
    if most_read >= 0.7 * instructions:
        return
    _cut_prompt_reported.add(model)
    sent = instructions + len_tokens(messages[len(leading) :], model)
    # A window of that size looks the same: Ollama reads 2050 tokens at 4096.
    without_tools = sent - tools
    if tools and 0.8 * without_tools <= read <= 1.2 * without_tools:
        logger.warning(
            "The model server read only %s of about %s tokens, so expect odd answers. "
            "Either its context window is too small and it cut off the start, where "
            "gptme's instructions are: give the model 32768 tokens or more (Ollama's "
            "default is 4096, see https://docs.ollama.com/context-length). Or the "
            "model's chat template has no place for tools: if a larger window changes "
            "nothing, start gptme with --tool-format markdown.",
            f"{read:,}",
            f"{round(sent, -2):,}",
        )
        return
    logger.warning(
        "The model server read only %s of about %s tokens. It cut off the start, "
        "where gptme's instructions are, so expect odd answers. Give the model a "
        "context window of 32768 tokens or more. Ollama's default is 4096, see "
        "https://docs.ollama.com/context-length",
        f"{read:,}",
        f"{round(sent, -2):,}",
    )


def _make_response_format(output_schema):
    """Convert a Pydantic schema to OpenAI response_format.

    Args:
        output_schema: Optional Pydantic BaseModel class

    Returns:
        OpenAI response_format dict or None if no schema
    """

    if output_schema is None:
        return None

    # Get the JSON schema from Pydantic model
    json_schema = output_schema.model_json_schema()

    # Extract schema name from model
    schema_name = output_schema.__name__

    return {
        "type": "json_schema",
        "json_schema": {"name": schema_name, "schema": json_schema, "strict": True},
    }


def _responses_api_enabled() -> bool:
    """Check whether the Responses API is enabled.

    Enabled by default for models that support it (gpt-5 class, o-series).
    Set GPTME_OPENAI_RESPONSES_API=0 to force Chat Completions for debugging.
    """
    value = os.environ.get("GPTME_OPENAI_RESPONSES_API")
    if value is None:
        return True  # default-on for supported models
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _should_use_responses_api(
    provider: Provider, model_meta: ModelMeta, client: OpenAI
) -> bool:
    return (
        provider == "openai"
        and model_meta.supports_responses_api
        and not _is_proxy(client)
        and _responses_api_enabled()
    )


def _supports_encrypted_reasoning(
    provider: Provider, model_meta: ModelMeta, client: OpenAI
) -> bool:
    """Return True when the endpoint supports ``include: ["reasoning.encrypted_content"]``."""
    if provider != "openai" or not model_meta.supports_reasoning:
        return False
    raw_base_url = getattr(client, "base_url", None)
    if raw_base_url is None:
        return True
    return str(raw_base_url).rstrip("/") == OPENAI_DEFAULT_BASE_URL.rstrip("/")


def _responses_reasoning_scope(
    provider: Provider, client: OpenAI, request_model: str
) -> str:
    # Encrypted items open only for the organization that got them, so a new
    # API key (``/account``) must not be sent the old key's items. Keyed by a
    # digest so the key itself never sits in the cache.
    base_url = str(getattr(client, "base_url", "") or "").rstrip("/")
    key = str(getattr(client, "api_key", "") or "")
    key_id = hashlib.sha256(key.encode()).hexdigest()
    return f"{provider}:{base_url}:{key_id}:{request_model}"


def _is_invalid_encrypted_content_error(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) != 400:
        return False
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("code") == "invalid_encrypted_content":
            return True
        if body.get("code") == "invalid_encrypted_content":
            return True
    return "invalid_encrypted_content" in str(exc)


def _create_responses_with_reasoning_retry(
    caller: Any,
    kwargs: dict[str, Any],
    timeout_kwargs: dict[str, Any],
    reasoning_scope: str | None,
    reserve: Callable[[], None],
) -> Any:
    """Send the request; once, resend without reasoning the backend refused.

    The resend is a real provider request, so it is held to the same limits as
    the first one: when the strict request allowance or the recovery budget has
    no request left, the original 400 is raised. A Stop that landed while the
    first request was pending aborts the resend. ``reserve`` debits the
    allowances just as the caller did before the first send.
    """
    from .recovery import (  # fmt: skip
        RecoveryBudgetExceeded,
        check_generation_gate,
        recovery_request_available,
    )

    try:
        return caller.responses.create(**kwargs, **timeout_kwargs)
    except Exception as exc:
        items = kwargs.get("input")
        if (
            reasoning_scope is not None
            and isinstance(items, list)
            and _is_invalid_encrypted_content_error(exc)
            and any(
                isinstance(item, dict) and item.get("type") == "reasoning"
                for item in items
            )
        ):
            kwargs["input"] = without_reasoning(items, reasoning_scope)
            if request_budget_exhausted() or not recovery_request_available():
                raise
            check_generation_gate()
            try:
                reserve()
            except RecoveryBudgetExceeded:
                # The deadline/allowance can expire after the availability check.
                # Reservation still forbids a send; retain the backend's reason.
                raise exc from None
            logger.warning("Backend refused earlier reasoning; retrying without it")
            return caller.responses.create(**kwargs, **timeout_kwargs)
        raise


_VALID_VERBOSITY = {"low", "medium", "high"}
_verbosity_warned = False  # warn at most once per process lifetime
# On Azure the name is the user's own deployment name, often without the dot:
# `gpt-35-turbo` is GPT-3.5 and `gpt-41` is GPT-4.1, so only 10-29 are two digits.
_GPT5_PLUS_RE = re.compile(r"^gpt-(?:[5-9]|[12]\d)")


def _supports_verbosity(model_meta: ModelMeta) -> bool:
    """Return True if the model belongs to the GPT-5+ family supporting `verbosity`."""
    return bool(_GPT5_PLUS_RE.match(model_meta.model))


def _make_responses_text_config(
    output_schema, model_meta: ModelMeta
) -> dict[str, Any] | None:
    text_config: dict[str, Any] = {}

    if output_schema is not None:
        text_config["format"] = {
            "type": "json_schema",
            "name": output_schema.__name__,
            "schema": output_schema.model_json_schema(),
            "strict": True,
        }

    if OPENAI_VERBOSITY and _supports_verbosity(model_meta):
        global _verbosity_warned
        if OPENAI_VERBOSITY not in _VALID_VERBOSITY:
            if not _verbosity_warned:
                logger.warning(
                    "OPENAI_VERBOSITY=%r is not one of %s; ignoring.",
                    OPENAI_VERBOSITY,
                    sorted(_VALID_VERBOSITY),
                )
                _verbosity_warned = True
        else:
            text_config["verbosity"] = OPENAI_VERBOSITY

    return text_config or None


def _prepare_messages_for_responses_api(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
) -> tuple[str | None, list[dict[str, Any]], list[dict[str, Any]] | None]:
    from .models import get_model  # fmt: skip

    model_meta = get_model(model)
    # Keep Responses metadata out of msgs2dicts/Chat Completions. Validate while
    # the original content is available, before file/tool transforms alter it.
    dicts = msgs2dicts(messages)
    for msg, message in zip(messages, dicts):
        captured = (msg.metadata or {}).get("responses_output")
        # Capture is text-only and cannot authorize bypassing file processing.
        if msg.role == "assistant" and captured and not (msg.files or msg.file_hashes):
            replay = replay_responses_output(msg.content, captured)
            if replay is not None:
                message["responses_items"] = replay
    if not tools:
        # Without tools, _handle_tools never turns ``@tool(call_id): ...`` text
        # into function_call items, so a result keyed by call_id would be
        # dropped as an orphan. Send unmatched results as labelled ``user``
        # text instead: a ``system`` message becomes ``developer`` input or,
        # at the start of a chunk, top-level ``instructions`` — which would
        # give tool output (possibly echoing untrusted files) instruction
        # priority over the request. A result that still pairs with a
        # replayed native ``function_call`` keeps its native form. Count
        # pending calls rather than collecting IDs, so a duplicate result for
        # one call cannot hide the second result from the summary.
        pending_calls: dict[str, int] = {}
        for message in dicts:
            if message["role"] == "assistant":
                # Tool results follow the turn that issued the calls, so calls
                # left pending from an earlier turn must not consume them: a
                # reused call_id would otherwise pair a result with the wrong
                # turn's call.
                pending_calls.clear()
                for item in message.get("responses_items", []):
                    if item.get("type") == "function_call":
                        replayed_id = item.get("call_id")
                        if replayed_id:
                            pending_calls[replayed_id] = (
                                pending_calls.get(replayed_id, 0) + 1
                            )
                continue
            result_call_id = message.get("call_id")
            if message["role"] != "system" or not result_call_id:
                continue
            if pending_calls.get(result_call_id, 0):
                pending_calls[result_call_id] -= 1
                continue
            message.pop("call_id")
            message["role"] = "user"
            content = message.get("content")
            if isinstance(content, list):
                message["content"] = [
                    {"type": "text", "text": "Tool result:"},
                    *content,
                ]
            else:
                message["content"] = f"Tool result:\n{content or ''}"
    messages_dicts: Iterable[dict[str, Any]] = _process_msgs(dicts, model_meta)

    if tools:
        messages_dicts = _merge_tool_results_with_same_call_id(
            _handle_tools(messages_dicts)
        )

    typed_messages = _transform_msgs_for_special_provider(messages_dicts, model_meta)
    messages_list = list(typed_messages)
    instructions, input_items = _messages_dicts_to_responses_input(messages_list)
    if note := text_tool_format_note(tools, instructions):
        instructions = clamp_responses_instructions(f"{instructions}\n\n{note}")
    responses_tools = (
        [_tool_spec_to_responses_tool(tool) for tool in tools] if tools else None
    )
    return instructions, input_items, responses_tools


def _extract_responses_reasoning(item: Any) -> str:
    """Extract reasoning text from a Responses API ``reasoning`` output item.

    Prefers the ``summary`` over the raw ``content``. Returns an empty string
    when no reasoning text is present. The caller logs it and embeds it in the
    response as a ``<think>`` block so the non-streaming path is consistent with
    ``stream()`` and the Anthropic provider, which both preserve reasoning.
    """
    summary = _obj_get(item, "summary") or []
    summary_text = "\n".join(
        part.text if hasattr(part, "text") else part.get("text", "") for part in summary
    ).strip()
    if summary_text:
        return summary_text

    content = _obj_get(item, "content") or []
    content_text = "\n".join(
        part.text if hasattr(part, "text") else part.get("text", "") for part in content
    ).strip()
    return content_text


def _init_openai_client(
    provider: Provider,
    api_key: str,
    base_url: str | None = None,
    timeout: float | _UnsetTimeout | NotGiven | None = None,
    default_headers: dict[str, str] | None = None,
) -> None:
    """Internal helper to create and register an OpenAI client for a provider.

    Handles Azure vs regular OpenAI client selection automatically.
    """
    from ..config import get_config  # fmt: skip

    # Shadow the SDK classes with lazy factories: constructing the real client
    # imports the openai SDK (~1s); defer that to first use (see _LazyClient).
    OpenAI = _lazy_client_factory("OpenAI")
    AzureOpenAI = _lazy_client_factory("AzureOpenAI")

    config = get_config()

    if timeout is None:
        timeout_str = config.get_env("LLM_API_TIMEOUT")
        timeout = parse_api_timeout(timeout_str, _UNSET_TIMEOUT)

    if provider == "azure":
        azure_endpoint = base_url or config.get_env_required("AZURE_OPENAI_ENDPOINT")
        clients[provider] = AzureOpenAI(
            api_key=api_key,
            api_version="2023-07-01-preview",
            azure_endpoint=azure_endpoint,
            timeout=timeout,
        )
    else:
        clients[provider] = OpenAI(
            api_key=api_key,
            base_url=base_url or None,
            timeout=timeout,
            **({"default_headers": default_headers} if default_headers else {}),
        )


def reinit(provider: Provider, api_key: str) -> None:
    """Reinitialize an OpenAI-compatible provider with a new API key at runtime.

    This is the counterpart to ``init()`` for the ``/account`` command.
    Currently only supports providers backed by a plain ``OpenAI`` client
    (e.g. openai, openrouter, deepseek, groq, xai, gemini, custom providers).
    Azure is not supported for runtime reinit.
    """
    if provider not in clients:
        raise ValueError(
            f"Cannot reinit provider {provider!r}: not currently initialized"
        )
    if provider == "azure":
        raise ValueError("Runtime credential switch not supported for Azure")
    existing = clients[provider]
    if isinstance(existing, _LazyClient) and existing._client is None:
        # Not yet materialized: read the recorded param instead of triggering
        # the SDK import just to reinit.
        raw_base_url = existing._kwargs.get("base_url")
    else:
        raw_base_url = getattr(existing, "base_url", None)
    base_url = str(raw_base_url) if raw_base_url else None
    _init_openai_client(provider, api_key=api_key, base_url=base_url)


def init(provider: Provider, config: Config):
    """Initialize OpenAI client for a given provider.

    Missing API keys raise here (fail fast at startup); the SDK client itself
    is constructed lazily on first use (see _LazyClient). Every provider is
    registered through ``_init_openai_client``, which injects
    ``max_retries=SDK_MAX_RETRIES`` via the lazy factory so SDK retries cannot
    stack on gptme's retry loop.
    """
    proxy_key = config.get_env("LLM_PROXY_API_KEY")
    proxy_url = config.get_env("LLM_PROXY_URL")

    # Set the proxy URL to the unified messages endpoint if not already set.
    if proxy_url:
        proxy_url = proxy_url.rstrip("/")
        if not proxy_url.endswith("/messages"):
            proxy_url += "/messages"

    # Get configurable API timeout (default: client's own default of 10 minutes)
    # If not set explicitly via LLM_API_TIMEOUT, we use NOT_GIVEN to let the
    # client use its own default behavior, which may evolve with future versions.

    timeout_str = config.get_env("LLM_API_TIMEOUT")
    timeout: float | _UnsetTimeout
    timeout = parse_api_timeout(timeout_str, _UNSET_TIMEOUT)

    if provider == "openai":
        api_key = proxy_key or _get_provider_api_key(config, provider, "OPENAI_API_KEY")
        # Pass the base URL explicitly: with base_url=None the OpenAI SDK reads
        # OPENAI_BASE_URL from the process env, which would send the OpenAI key
        # to the local/ server that variable names (#5179). LLM_PROXY_URL is
        # the supported way to reroute openai/ traffic.
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url=proxy_url or OPENAI_DEFAULT_BASE_URL,
            timeout=timeout,
        )
    elif provider == "azure":
        api_key = config.get_env_required("AZURE_OPENAI_API_KEY")
        azure_endpoint = config.get_env_required("AZURE_OPENAI_ENDPOINT")
        _init_openai_client(
            provider, api_key=api_key, base_url=azure_endpoint, timeout=timeout
        )
    elif provider == "openrouter":
        api_key = proxy_key or _get_provider_api_key(
            config, provider, "OPENROUTER_API_KEY"
        )
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url=proxy_url or "https://openrouter.ai/api/v1",
            timeout=timeout,
        )
    elif provider == "opencode-go":
        api_key = _get_provider_api_key(config, provider, "OPENCODE_API_KEY")
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url="https://opencode.ai/inference/go/openai/v1",
            timeout=timeout,
        )
    elif provider == "requesty":
        api_key = proxy_key or _get_provider_api_key(
            config, provider, "REQUESTY_API_KEY"
        )
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url=proxy_url or "https://router.requesty.ai/v1",
            timeout=timeout,
        )
    elif provider == "gptme":
        from .llm_gptme import get_api_key, get_base_url, is_gptme_proxy_url

        instance_id = (config.get_env("GPTME_INSTANCE_ID") or "").strip()
        if proxy_url and (proxy_key or is_gptme_proxy_url(proxy_url, instance_id)):
            base_url = proxy_url
            api_key = proxy_key or get_api_key(config)
        else:
            # LLM_PROXY_URL is process-wide and may name a proxy for another
            # provider. Without its own key, keep the gptme.ai credential off
            # it and talk to gptme.ai directly (#6006).
            if proxy_url:
                logger.debug(
                    "LLM_PROXY_URL is not the gptme.ai proxy and LLM_PROXY_API_KEY "
                    "is unset; sending gptme models to gptme.ai directly"
                )
            base_url = get_base_url(config)
            api_key = get_api_key(config)
        _init_openai_client(
            provider, api_key=api_key, base_url=base_url, timeout=timeout
        )
    elif provider == "gemini":
        api_key = _get_provider_api_key(config, provider, "GEMINI_API_KEY")
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta",
            timeout=timeout,
        )
    elif provider == "xai":
        api_key = _get_provider_api_key(config, provider, "XAI_API_KEY")
        _init_openai_client(
            provider, api_key=api_key, base_url="https://api.x.ai/v1", timeout=timeout
        )
    elif provider == "grok-subscription":
        # SuperGrok subscription: OAuth token from grok CLI or gptme auth flow.
        # Routes through the grok-build subscription proxy (cli-chat-proxy.grok.com)
        # which requires the api:access scope in the JWT — same endpoint used by
        # other SuperGrok harnesses (openclaw, pi, etc.).
        from .llm_grok_subscription import GROK_CLIENT_VERSION, GROK_PROXY_URL, get_auth

        auth = get_auth()
        _init_openai_client(
            provider,
            api_key=auth.access_token,
            base_url=GROK_PROXY_URL,
            default_headers={"x-grok-client-version": GROK_CLIENT_VERSION},
            timeout=timeout,
        )
        return  # _init_openai_client already assigned clients[provider]
    elif provider == "groq":
        api_key = _get_provider_api_key(config, provider, "GROQ_API_KEY")
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=timeout,
        )
    elif provider == "deepseek":
        api_key = _get_provider_api_key(config, provider, "DEEPSEEK_API_KEY")
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
            timeout=timeout,
        )
    elif provider == "moonshot":
        api_key = _get_provider_api_key(config, provider, "MOONSHOT_API_KEY")
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url="https://api.moonshot.ai/v1",
            timeout=timeout,
        )
    elif provider == "nvidia":
        api_key = _get_provider_api_key(config, provider, "NVIDIA_API_KEY")
        _init_openai_client(
            provider,
            api_key=api_key,
            base_url="https://integrate.api.nvidia.com/v1",
            timeout=timeout,
        )
    elif provider == "local":
        # OPENAI_API_BASE renamed to OPENAI_BASE_URL: https://github.com/openai/openai-python/issues/745
        api_base = config.get_env("OPENAI_API_BASE")
        api_base = api_base or config.get_env("OPENAI_BASE_URL")
        # Without an address it is Ollama's own, as in the list of models. Whatever
        # listens there wasn't named by the user, so it doesn't get their key.
        api_key = (config.get_env("OPENAI_API_KEY") if api_base else None) or "ollama"
        api_base = api_base or OLLAMA_DEFAULT_BASE_URL
        _init_openai_client(
            provider, api_key=api_key, base_url=api_base, timeout=timeout
        )
    else:
        # Check if this is a custom provider (config-file based)
        custom_provider = next(
            (p for p in config.user.providers if p.name == provider), None
        )
        if custom_provider:
            api_key = custom_provider.get_api_key(config)
            _init_openai_client(
                provider,
                api_key=api_key,
                base_url=custom_provider.base_url,
                timeout=timeout,
            )
        else:
            # Check if this is a plugin provider (entry-point based)
            from .provider_plugins import get_provider_plugin  # fmt: skip

            plugin = get_provider_plugin(str(provider))
            if plugin:
                if plugin.api_key_env:
                    api_key = config.get_env(plugin.api_key_env) or ""
                    if not api_key:
                        from ..credentials import missing_key_error

                        raise missing_key_error(
                            plugin.api_key_env,
                            f"Missing environment variable {plugin.api_key_env} "
                            f"required by provider plugin {plugin.name!r}",
                        )
                else:
                    # Provider uses no API key (e.g. per-request payment)
                    api_key = "no-key"
                if not plugin.base_url:
                    raise ValueError(
                        f"Provider plugin {plugin.name!r} has no base_url; "
                        "requests would silently go to the default OpenAI endpoint"
                    )
                _init_openai_client(
                    provider,
                    api_key=api_key,
                    base_url=plugin.base_url,
                    timeout=timeout,
                )
            else:
                raise ValueError(f"Unknown provider: {provider}")

    assert clients[provider], f"Provider {provider} not initialized"


def get_client(provider: Provider) -> OpenAI:
    """Get client for specific provider, initializing if needed."""
    if provider not in clients:
        init(provider, get_config())
    return record_sent_key(clients[provider])


def has_client(provider: Provider) -> bool:
    """Return whether a client already exists without triggering lazy init."""
    return provider in clients


def _prep_o1(msgs: Iterable[Message]) -> Generator[Message, None, None]:
    # prepare messages for OpenAI O1, which doesn't support the system role
    # and requires the first message to be from the user
    for msg in msgs:
        # Don't convert system messages that have call_id (tool results)
        # as they need to be converted to tool messages by _handle_tools
        if msg.role == "system" and msg.call_id is None:
            msg = msg.replace(
                role="user", content=f"<system>\n{msg.content}\n</system>"
            )
        yield msg


def _fold_mid_system(
    msgs: list[Message], fold_tool_results: bool = False
) -> Generator[Message, None, None]:
    """Fold non-leading system messages into user messages for models/servers
    that reject system messages anywhere except the first position.

    The first system message is kept as-is; every subsequent system message
    (without a call_id — those are tool results handled separately, unless
    ``fold_tool_results`` says that no tools are sent) is wrapped
    in ``<system>…</system>`` and re-emitted as a user message, exactly like
    ``_prep_o1`` does.  This handles Qwen3.5 and any other chat template that
    raises ``System message must be at the beginning`` on non-leading system
    messages.

    Activation: ``ModelMeta.supports_mid_system = False`` **or** the env var
    ``GPTME_FOLD_SYSTEM_MESSAGES=1``.
    """
    leading_system_seen = False
    for msg in msgs:
        if msg.role == "system" and (msg.call_id is None or fold_tool_results):
            if not leading_system_seen:
                # Keep the very first system message in place
                leading_system_seen = True
                yield msg
            else:
                # Fold subsequent system messages into user-role wrapper
                yield msg.replace(
                    role="user",
                    content=f"<system>\n{msg.content}\n</system>",
                    call_id=None,
                )
        else:
            if msg.role != "system":
                # Once we've seen a non-system message, all future system
                # messages are definitely non-leading
                leading_system_seen = True
            yield msg


def _merge_consecutive(msgs: Iterable[Message]) -> Generator[Message, None, None]:
    # if consecutive messages from same role, merge them
    # Do NOT merge when call_ids differ — parallel tool results have distinct call_ids
    # and merging them drops all but the first, causing a 400 on reasoning models.
    last_message = None
    for msg in msgs:
        if last_message is None:
            last_message = msg
            continue

        if last_message.role == msg.role and last_message.call_id == msg.call_id:
            last_message = last_message.concat(msg)
            continue
        else:
            yield last_message
            last_message = msg

    if last_message:
        yield last_message


def _prep_deepseek_reasoner(msgs: list[Message]) -> Generator[Message, None, None]:
    yield msgs[0]
    yield from _merge_consecutive(_prep_o1(msgs[1:]))


@lru_cache(maxsize=2)
def _is_proxy(client: OpenAI) -> bool:
    proxy_url = get_config().get_env("LLM_PROXY_URL")
    # If client has the proxy URL set, it is using the proxy
    if not proxy_url:
        return False
    # Apply the same /messages normalization that init() applies before building the client,
    # so the comparison never fails due to a missing suffix or trailing slash.
    proxy_url = proxy_url.rstrip("/")
    if not proxy_url.endswith("/messages"):
        proxy_url = proxy_url + "/messages"
    # Normalize URLs for comparison (remove trailing slashes)
    return str(client.base_url).rstrip("/") == proxy_url.rstrip("/")


class NotAChatReplyError(ValueError):
    """The server answered, but with something other than a chat reply."""


def _describe_non_json_reply(provider: str, client: OpenAI, http_response) -> str:
    """Explain a reply that the SDK could only read as text, such as a web page.

    The text goes into the conversation, so only scheme, host and port of the
    URL are named: a login or a path can carry credentials.
    """
    from .recovery import _netloc  # fmt: skip

    content_type = http_response.headers.get("content-type", "").split(";")[0]
    kind = "a web page" if "html" in content_type else "something that isn't JSON"
    url = urlsplit(str(http_response.url))
    server = f"{url.scheme}://{_netloc(url.hostname or '', url.port)}"
    text = f"{provider} answered {server} with {kind}, not a chat reply."
    if (provider == "local" or is_custom_provider(provider)) and not urlsplit(
        str(client.base_url)
    ).path.rstrip("/").endswith("/v1"):
        text += " Check the base URL: it usually ends in /v1."
    return text


def is_tool_calls_unsupported(e: BaseException) -> bool:
    """Whether the server refused the request because it can't do native tool calls."""
    if getattr(e, "status_code", None) != 400:
        return False
    text = f"{e} {getattr(e, 'body', None)}".lower()
    return (
        "does not support tools" in text  # Ollama
        or "tool choice requires" in text  # vLLM
    )


def _handle_openai_transient_error(
    e, attempt, max_retries, base_delay, generation=None
):
    """Handle OpenAI API transient errors with exponential backoff.

    Retries on:
    - 5xx server errors (500-599): Internal errors, bad gateway, service unavailable, etc.
    - 429 rate limit errors other than exhausted billing quota
    - Connection errors: Network issues, timeouts
    - httpx transport/protocol errors: Incomplete reads, server disconnects mid-stream
    """
    # A thread-mode cancel must not be classified as a transient connection
    # error. The SDK, this backoff, and recovery would otherwise send it again.
    if isinstance(e, RequestAborted):
        raise e
    if request_aborted():
        raise RequestAborted("Subagent cancelled during provider request") from e

    from openai import (
        APIConnectionError,
        APIError,
        APIStatusError,
        RateLimitError,
    )

    try:
        httpx = importlib.import_module("httpx")
    except ImportError:
        httpx = None
    # openai 3 streams over httpx2, so mid-stream transport errors are httpx2's.
    try:
        httpx2 = importlib.import_module("httpx2")
    except ImportError:
        httpx2 = None

    # Allow tests to override max_retries via environment variable
    # This breaks out of the retry loop early to prevent test timeouts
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

    if isinstance(e, ResponsesStreamError):
        # Explicit failures keep their provider code so permanent errors do not
        # inherit the blanket retry policy for malformed/disconnected streams.
        should_retry = e.code in {
            "rate_limit_exceeded",
            "server_is_overloaded",
            "service_unavailable_error",
        }
    elif isinstance(e, RateLimitError):
        should_retry = not is_quota_exhausted(e)
    elif isinstance(e, APIConnectionError):
        # Connection errors are transient
        should_retry = True
    elif httpx is not None and isinstance(e, httpx.NetworkError | httpx.ProtocolError):
        # httpx transport/protocol errors (server disconnects mid-stream, incomplete reads)
        should_retry = True
    elif httpx2 is not None and isinstance(
        e, httpx2.NetworkError | httpx2.ProtocolError | httpx2.TimeoutException
    ):
        # openai 3 streams over httpx2. Stalled streams surface as raw
        # TimeoutExceptions (the SDK doesn't wrap body-iteration errors), and
        # they were retried before they stopped being converted to httpx errors.
        should_retry = True
    elif isinstance(e, APIStatusError):
        # Retry on all 5xx server errors (transient)
        if 500 <= e.status_code < 600 or e.status_code in (408, 409):
            should_retry = True
        else:
            # Check for known transient issues in error message, body, or string repr
            # This catches OpenRouter proxying Anthropic's "Overloaded" errors
            error_texts = []
            if hasattr(e, "message"):
                error_texts.append(str(e.message))
            if hasattr(e, "body") and e.body:
                # Body can be dict with 'error' key or other formats
                if isinstance(e.body, dict):
                    error_texts.append(str(e.body.get("error", "")))
                    error_texts.append(str(e.body.get("message", "")))
                error_texts.append(str(e.body))
            # Also check string representation as fallback
            error_texts.append(str(e))

            combined_error = " ".join(error_texts).lower()
            if any(
                keyword in combined_error
                for keyword in ["overload", "internal", "timeout"]
            ):
                should_retry = True
            elif e.status_code == 402:
                # 402 Payment Required is non-transient (we never retry it),
                # but the bare APIStatusError is opaque. Surface an actionable
                # diagnostic when the body identifies a credits/budget cause.
                # A generic 402 (e.g. "Unauthorized") gets no diagnostic so we
                # don't mislabel auth failures as out-of-credits.
                # The diagnostic is advice only: the error raised below carries the
                # provider's reason, and quoting it here showed it twice.
                from .recovery import restore_provider_reason  # fmt: skip

                restore_provider_reason(e)  # str(e) can be just the code
                if any(
                    hint in combined_error
                    for hint in (
                        "affordable",
                        # not just "more credits": gptme.ai says "Please add
                        # more credits" when the account has none left
                        "requires more credits",
                        "fewer max_tokens",
                    )
                ):
                    # OpenRouter reserves model.max_output + reasoning_budget
                    # worth of credits when max_tokens is omitted. A partially-
                    # spent key then rejects requests as 402 even with plenty of
                    # room for the actual response. Say how to lower the
                    # reservation; the raised error names the affordable size.
                    # See: https://github.com/gptme/gptme/issues/2383
                    logger.warning(
                        "OpenAI/OpenRouter 402 insufficient credits — the request "
                        "reservation exceeds available key budget. Lower the "
                        "reservation by setting --max-tokens (or GPTME_MAX_TOKENS), "
                        "or top up / switch the key."
                    )
                elif any(
                    hint in combined_error
                    for hint in (
                        "insufficient credit",
                        "out of credit",
                        "no credits",
                        "insufficient_quota",
                        "insufficient funds",
                        "insufficient balance",
                        "credit balance",
                    )
                ):
                    # Generic out-of-credits / payment-required from a provider
                    # or gateway (e.g. the gptme.ai LLM gateway). Non-transient:
                    # the account/key needs a top-up or switch, retrying will not
                    # help. See: https://github.com/gptme/gptme-cloud/issues/61
                    logger.warning(
                        "402 payment required — the provider or gateway reports "
                        "the account is out of credits. Top up or switch the API "
                        "key / account; gptme will not retry."
                    )
            elif is_tool_calls_unsupported(e):
                logger.warning(
                    "The server does not accept native tool calls for this model. "
                    "Start gptme with --tool-format markdown to use tools without them."
                )
    elif isinstance(e, APIError):
        # Plain APIError: the OpenAI SDK raises this (not APIStatusError) when
        # an OpenAI-compatible provider sends an error inside an HTTP-200
        # stream body ({"error": {...}}), e.g. OpenRouter proxying an upstream
        # "Overloaded". The identical error delivered as an HTTP status is
        # retried above, so apply the same keyword check here. Only reached
        # while no content has been yielded (the generator retry wrapper
        # enforces that invariant before calling this handler).
        error_texts = []
        if hasattr(e, "message"):
            error_texts.append(str(e.message))
        if hasattr(e, "body") and e.body:
            if isinstance(e.body, dict):
                error_texts.append(str(e.body.get("error", "")))
                error_texts.append(str(e.body.get("message", "")))
            error_texts.append(str(e.body))
        error_texts.append(str(e))

        combined_error = " ".join(error_texts).lower()
        if any(
            keyword in combined_error
            for keyword in (
                "overload",
                "internal",
                "timeout",
                "rate limit",
                "server_error",
            )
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
    # A thread-mode subagent must not sleep past its deadline.
    try:
        left = remaining_subagent_timeout()
    except TimeoutError:
        raise e from None
    if left is not None and delay >= left:
        raise e
    status_code = getattr(e, "status_code", "unknown")
    logger.warning(
        f"OpenAI API transient error (status {status_code}), "
        f"retrying in {delay}s (attempt {attempt + 1}/{max_retries})"
    )
    # Imported here: recovery imports the adapters' shared helpers.
    from .recovery import notify_retry, retry_wait_aborted

    notify_retry(attempt + 1, max_retries, e, delay)
    if backoff_wait(delay, generation, retry_wait_aborted):
        if request_aborted():
            raise RequestAborted("Subagent cancelled during provider retry") from e
        logger.warning("Retry backoff aborted, re-raising original error")
        raise e


# OpenRouter 402 body for a key that cannot cover the reservation:
# "... You requested up to 65536 tokens, but can only afford 21845. ..."
_AFFORDABLE_RE = re.compile(r"can only afford (\d+)")
# Below this, a retry would only produce a reply that is cut off again.
_MIN_AFFORDABLE_MAX_TOKENS = 1024


def affordable_max_tokens(e: Exception, current: int | None) -> int | None:
    """Return the affordable output size from an OpenRouter 402, if retrying helps.

    OpenRouter reserves credits for the full ``max_tokens``. A partially spent
    key rejects the request and names the size it can afford. Returns that
    size when it is usable and smaller than ``current``; otherwise ``None``.
    """
    from openai import APIStatusError

    if not isinstance(e, APIStatusError) or e.status_code != 402:
        return None
    match = _AFFORDABLE_RE.search(f"{e.body} {e}")
    if not match:
        return None
    affordable = int(match.group(1))
    if affordable < _MIN_AFFORDABLE_MAX_TOKENS:
        return None
    if current is not None and affordable >= current:
        return None
    return affordable


def _retry_at_affordable_size(
    e: Exception, kwargs: dict[str, Any], already_retried: bool
) -> bool:
    """Lower ``kwargs["max_tokens"]`` to the affordable size; True to retry.

    The resend is a real provider request, so it counts against the reply's
    recovery budget and any strict ``request_limits`` allowance, like other
    corrected resends. When neither has a request left, the original 402 and
    its diagnostic are raised instead of a budget-exceeded error. A bound
    generation gate (Stop) aborts the resend by raising.

    An explicit size (``--max-tokens`` or ``GPTME_MAX_TOKENS``, flagged as
    ``max_tokens_explicit``) is not lowered: the 402 and its diagnostic
    surface instead (gptme/gptme#6423).
    """
    from .recovery import check_generation_gate, recovery_request_available

    if already_retried or "max_tokens" not in kwargs:
        return False
    if kwargs.get("max_tokens_explicit"):
        return False
    if request_budget_exhausted() or not recovery_request_available():
        return False
    affordable = affordable_max_tokens(e, kwargs["max_tokens"])
    if affordable is None:
        return False
    # A Stop that landed while the first request was pending must not start
    # another provider request (raises to abort, like the backoff waits).
    check_generation_gate()
    logger.warning(
        "Key cannot afford max_tokens=%s; retrying once with max_tokens=%d. "
        "Set GPTME_MAX_TOKENS to choose the size.",
        kwargs["max_tokens"],
        affordable,
    )
    kwargs["max_tokens"] = affordable
    return True


def retry_on_openai_error(
    max_retries: int | None = None, base_delay: float = DEFAULT_BASE_DELAY
):
    """Decorator to retry functions on OpenAI API transient errors with exponential backoff.

    Handles 5xx server errors, rate limits, and other transient API issues.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            from .recovery import recovery_active

            attempts = (
                1
                if recovery_active()
                else bounded_attempts(
                    max_retries if max_retries is not None else get_max_retries()
                )
            )
            # Capture the retry generation once per call: if test teardown
            # interrupts pending retries after this point, every backoff wait
            # for this call aborts immediately (even attempts started later).
            generation = current_generation()
            # The affordable-size retry is a corrected request, not a transient
            # retry, so it does not use up an attempt.
            attempt = 0
            affordable_retried = False
            while attempt < attempts:
                # A thread-mode cancel must not start another request after the
                # in-flight one was aborted, including during retry backoff.
                if request_aborted():
                    raise RequestAborted("Subagent cancelled before provider request")
                try:
                    return func(*args, **kwargs)
                except RequestAborted:
                    raise
                except Exception as e:
                    if request_aborted():
                        raise RequestAborted(
                            "Subagent cancelled during provider request"
                        ) from e
                    if _retry_at_affordable_size(e, kwargs, affordable_retried):
                        affordable_retried = True
                        continue
                    _handle_openai_transient_error(
                        e, attempt, attempts, base_delay, generation=generation
                    )
                    attempt += 1
            # _handle_openai_transient_error raises on last attempt,
            # but guard against silent None return if logic changes
            raise RuntimeError("retry exhausted without raising")  # pragma: no cover

        return wrapper

    return decorator


def retry_generator_on_openai_error(
    max_retries: int | None = None, base_delay: float = DEFAULT_BASE_DELAY
):
    """Decorator to retry generator functions on OpenAI API transient errors with exponential backoff.

    Handles 5xx server errors, rate limits, and other transient API issues.

    Note: Retries only happen if no content has been yielded yet. Once streaming
    has started, errors are raised immediately to prevent duplicate output.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            from .recovery import recovery_active

            attempts = (
                1
                if recovery_active()
                else (max_retries if max_retries is not None else get_max_retries())
            )
            # Capture the retry generation once per call (see retry_abort.py).
            generation = current_generation()
            # See retry_on_openai_error: the affordable-size retry is free.
            attempt = 0
            affordable_retried = False
            while attempt < attempts:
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
                    if _retry_at_affordable_size(e, kwargs, affordable_retried):
                        affordable_retried = True
                        continue
                    _handle_openai_transient_error(
                        e, attempt, attempts, base_delay, generation=generation
                    )
                    attempt += 1
            # _handle_openai_transient_error raises on last attempt,
            # but guard against silent None return if logic changes
            raise RuntimeError("retry exhausted without raising")  # pragma: no cover

        return wrapper

    return decorator


def _maybe_apply_verbosity(body: dict[str, Any], model_meta: ModelMeta) -> None:
    """Add verbosity request-body field for GPT-5+ models when set.

    GPT-5 family models support a `verbosity` parameter to control output length.
    Unset or invalid values result in the parameter being omitted (OpenAI default
    of "medium" applies).
    """
    global _verbosity_warned
    if not OPENAI_VERBOSITY:
        return
    if not _supports_verbosity(model_meta):
        return
    if OPENAI_VERBOSITY not in _VALID_VERBOSITY:
        if not _verbosity_warned:
            logger.warning(
                "OPENAI_VERBOSITY=%r is not one of %s; ignoring.",
                OPENAI_VERBOSITY,
                sorted(_VALID_VERBOSITY),
            )
            _verbosity_warned = True
        return
    body["verbosity"] = OPENAI_VERBOSITY


def _gptme_api_model(
    provider: Provider,
    model_meta: ModelMeta,
    is_proxy: bool,
    model: str,
    base_model: str,
) -> str:
    """Model name to send on the wire.

    For gptme cloud models, send the backend-prefixed id (e.g. "openai/gpt-5",
    "openrouter/openai/gpt-5.4") so the gateway routes to the right backend.
    Otherwise keep the existing behaviour: provider-prefixed under LLM_PROXY,
    bare model name otherwise.
    """
    if provider == "gptme" and "/" in model_meta.model:
        return model_meta.model
    return model if is_proxy else base_model


# OpenAI's reasoning-era models reject `max_tokens` and require
# `max_completion_tokens`: the o-series (o1, o3, o4, o5, ...) and gpt-5 and
# later (gpt-5..gpt-9, gpt-10+). Matched by family so new releases in these
# lines keep working without a code change; older models (gpt-4o, etc.) keep
# `max_tokens`.
_OPENAI_MAX_COMPLETION_RE = re.compile(r"^(?:o\d|gpt-(?:[5-9]|\d\d))")


def _max_tokens_param_name(provider: Provider, api_model: str) -> str:
    """Choose between ``max_tokens`` and ``max_completion_tokens``.

    Applies only when the request actually targets OpenAI's API: the native
    ``openai`` provider, or a gptme cloud model whose backend is openai.
    OpenRouter (including openrouter-backed gptme models) keeps ``max_tokens``.
    """
    targets_openai = provider == "openai" or (
        provider == "gptme" and api_model.startswith("openai/")
    )
    if targets_openai:
        bare = api_model.rsplit("/", 1)[-1].split("@")[0].lower()
        if _OPENAI_MAX_COMPLETION_RE.match(bare):
            return "max_completion_tokens"
    return "max_tokens"


def _sdk_client(client: Any) -> Any:
    """The real SDK client, materializing a lazy proxy without copying it."""
    if isinstance(client, _LazyClient):
        return client._materialize()
    return client


@contextmanager
def _cancellable_caller(send_client: Any, shared_client: Any) -> Iterator[Any]:
    """Yield the client for one non-streaming send.

    ``http_client`` is the shared provider client's HTTP client. The helper
    owns the replace-or-keep decision: an SDK default wrapper is rebuilt in
    that SDK's client class, and a user-supplied client is not replaced.
    Timeout and redirects come from the client that will send, so a bounded
    deadline and redirect policy are kept. SDK retries are pinned off on the
    private send so a socket abort is not replayed inside the SDK.
    """
    sdk = _sdk_client(send_client)
    http = getattr(sdk, "_client", None)
    follow = getattr(http, "follow_redirects", True)
    follow_redirects = follow if isinstance(follow, bool) else True
    timeout = getattr(sdk, "timeout", None)
    if (
        timeout is None
        or isinstance(timeout, bool)
        or type(timeout).__name__ == "NotGiven"
    ):
        timeout = None
    with owned_provider_client(
        timeout,
        follow_redirects=follow_redirects,
        http_client=getattr(_sdk_client(shared_client), "_client", None),
    ) as owned:
        if owned is None:
            yield sdk
            return
        yield sdk.with_options(http_client=owned, max_retries=SDK_MAX_RETRIES)


@retry_on_openai_error()
def chat(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    output_schema=None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    *,
    max_tokens_explicit: bool = False,
) -> tuple[str, MessageMetadata | None]:
    # This will generate code and such, so we need appropriate temperature and top_p params
    # top_p controls diversity, temperature controls randomness
    # max_tokens_explicit is read from kwargs by _retry_at_affordable_size.

    from . import _get_base_model, get_provider_from_model  # fmt: skip
    from .models import get_model  # fmt: skip

    provider = get_provider_from_model(model)
    client = get_client(provider)
    is_proxy = _is_proxy(client)

    base_model = _get_base_model(model)
    model_meta = get_model(model)
    is_reasoner = model_meta.supports_reasoning

    # make the model name prefix with the provider if using LLM_PROXY, to make proxy aware of the provider
    api_model = _gptme_api_model(provider, model_meta, is_proxy, model, base_model)
    reasoning_effort = _resolve_reasoning_effort(provider, model_meta)

    if _should_use_responses_api(provider, model_meta, client):
        instructions, input_items, responses_tools = (
            _prepare_messages_for_responses_api(messages, model, tools)
        )
        text_config = _make_responses_text_config(output_schema, model_meta)
        request_model = _request_model(provider, model_meta, api_model)
        reasoning_scope: str | None = None
        if _supports_encrypted_reasoning(provider, model_meta, client):
            reasoning_scope = _responses_reasoning_scope(
                provider, client, request_model
            )
            input_items = with_reasoning(input_items, reasoning_scope)

        response_kwargs: dict[str, Any] = {
            "model": request_model,
            "input": input_items,
            "store": False,
        }
        if reasoning_scope is not None:
            response_kwargs["include"] = ["reasoning.encrypted_content"]
        if instructions is not None:
            response_kwargs["instructions"] = instructions
        if responses_tools is not None:
            response_kwargs["tools"] = responses_tools
        if text_config is not None:
            response_kwargs["text"] = text_config
        if max_tokens is not None:
            response_kwargs["max_output_tokens"] = max_tokens
        if reasoning_effort is not None:
            response_kwargs["reasoning"] = {"effort": reasoning_effort}
        if not is_reasoner:
            response_kwargs["temperature"] = _get_temperature(
                provider, model_meta, temperature=temperature
            )
            top_p_value = _get_top_p(provider, model_meta, top_p=top_p)
            if top_p_value is not None:
                response_kwargs["top_p"] = top_p_value

        with bounded_client(client, str(provider)) as send_client:
            from .recovery import reserve_recovery_request

            def reserve() -> None:
                reserve_request(send_client, str(provider), response_kwargs)
                reserve_recovery_request()

            reserve()
            with _cancellable_caller(send_client, client) as caller:
                response = _create_responses_with_reasoning_retry(
                    caller,
                    response_kwargs,
                    _subagent_timeout_kwargs(send_client),
                    reasoning_scope,
                    reserve,
                )
        # A failed generation can still carry usage and partial output.
        status = _obj_get(response, "status")
        incomplete = status == "incomplete"
        details = _obj_get(response, "incomplete_details", None)
        if incomplete:
            logger.warning(
                "Responses API response ended incomplete (reason=%s); "
                "output may be truncated",
                _obj_get(details, "reason", None) or "unknown",
            )

        def record(success: bool) -> MessageMetadata | None:
            return _record_usage(
                response.usage,
                model,
                reasoning_effort=reasoning_effort,
                served_model=served_model_from(response),
                success=success,
            )

        if status == "failed":
            record(success=False)
            raise ResponsesStreamError.from_error(
                "response.failed", _obj_get(response, "error")
            )

        output_chunks: list[tuple[str, bool]] = []
        phases = ResponsesPhaseCapture()
        reasoning_capture = (
            ReasoningCapture(reasoning_scope) if reasoning_scope is not None else None
        )
        parsed = False
        try:
            preserve_items = any(
                _obj_get(item, "type") == "message"
                and isinstance(_obj_get(item, "phase"), str)
                for item in response.output
            )
            for index, item in enumerate(response.output):
                phases.output_item(index, item)
                if reasoning_capture is not None:
                    reasoning_capture.output_item(item)
                item_type = _obj_get(item, "type")
                if item_type == "reasoning":
                    if reasoning_text := _extract_responses_reasoning(item):
                        logger.debug("Reasoning content: %s", reasoning_text)
                        output_chunks.append(
                            (
                                f"<think>\n{sanitize_think_delimiters(reasoning_text)}\n</think>",
                                False,
                            )
                        )
                elif item_type == "function_call":
                    call = _ResponseFunctionCall(
                        item_id=(_obj_get(item, "id") or "").strip()
                    )
                    call.snapshot(item)
                    call.name = call.name.strip()
                    call.call_id = call.call_id.strip()
                    if chunk := call.chunk():
                        # Non-streaming output joins all chunks with a newline below.
                        output_chunks.append((chunk.removeprefix("\n"), True))
                elif item_type == "message":
                    parts: list[str] = []
                    for part in _obj_get(item, "content", []) or []:
                        part_type = _obj_get(part, "type")
                        if part_type == "output_text":
                            parts.append(_obj_get(part, "text", ""))
                        elif part_type == "refusal":
                            parts.append(_obj_get(part, "refusal", ""))
                    # Preserve intra-message content boundaries without inventing a
                    # newline between parts. Legacy unphased output is unchanged.
                    if parts:
                        output_chunks.extend(
                            (part, False)
                            for part in (["".join(parts)] if preserve_items else parts)
                        )
            parsed = True
        finally:
            # Recorded once the output is known: a reply without any raises
            # below. Also when parsing raises, since the request was billed.
            empty_message = parsed and _is_empty_message(response.output)
            metadata = record(
                success=parsed
                and not incomplete
                and (
                    any(text.strip() for text, _ in output_chunks)
                    or _empty_stream_ends_turn(
                        response.usage,
                        model,
                        received_output=any(text for text, _ in output_chunks),
                        empty_message=empty_message,
                    )
                )
            )
        if incomplete:
            metadata = metadata or {"model": model}
            metadata["incomplete"] = True
        if empty_message:
            metadata = metadata or {"model": model}
            metadata["empty_message"] = True

        if not output_chunks:
            if incomplete and _obj_get(details, "reason", None) == "max_output_tokens":
                # A reasoning model spent the whole budget on thinking.
                raise EmptyResponseError("length", metadata)
            raise EmptyResponseError(
                _obj_get(details, "reason", None),
                metadata,
                "Responses API returned no usable output items",
            )
        separator = "\n"
        content = separator.join(
            _keep_calls_outside_fences(
                [(text, call) for text, call in output_chunks if text], separator
            )
        )
        return content, phases.metadata(metadata, content, prose_separator=separator)

    from openai.types.chat import ChatCompletionMessageToolCall  # fmt: skip

    messages_dicts, tools_dict = _prepare_messages_for_api(messages, model, tools)
    response_format = _make_response_format(output_schema)

    # Build optional kwargs to avoid NOT_GIVEN/Omit type mismatch
    optional_kwargs: dict[str, Any] = {}
    if not is_reasoner:
        optional_kwargs["temperature"] = _get_temperature(
            provider, model_meta, temperature=temperature
        )
        top_p_value = _get_top_p(provider, model_meta, top_p=top_p)
        if top_p_value is not None:
            optional_kwargs["top_p"] = top_p_value
    if tools_dict:
        optional_kwargs["tools"] = tools_dict
    if response_format is not None:
        optional_kwargs["response_format"] = response_format
    if max_tokens is not None:
        optional_kwargs[_max_tokens_param_name(provider, api_model)] = max_tokens

    def _chat_create(relaxed_privacy: bool = False) -> Any:
        with bounded_client(client, str(provider)) as send_client:
            reserve_request(
                send_client,
                str(provider),
                {"messages": messages_dicts},
                relaxed_parameters=relaxed_privacy,
            )
            from .recovery import reserve_recovery_request

            reserve_recovery_request()
            with _cancellable_caller(send_client, client) as caller:
                return caller.chat.completions.with_raw_response.create(
                    model=_request_model(provider, model_meta, api_model),
                    messages=cast(list, messages_dicts),
                    extra_headers=extra_headers(provider, caller),
                    extra_body=extra_body(
                        provider,
                        model_meta,
                        max_tokens=max_tokens,
                        relaxed_privacy=relaxed_privacy,
                    ),
                    **_subagent_timeout_kwargs(send_client),
                    **optional_kwargs,
                )

    # Strict request bounds reject relaxed routing, so the memo must not apply
    # to them: a bounded selector call may still succeed strict even when a
    # larger tool call recently needed relaxed routing.
    _start_relaxed = (
        _uses_openrouter_backend(provider, model_meta)
        and not strict_request_bounds_active()
        and _openrouter_relaxed_remembered(f"{provider}:{model_meta.model}")
    )
    _used_relaxed_fallback = False
    try:
        raw_response = _chat_create(relaxed_privacy=_start_relaxed)
    except RequestAborted:
        raise
    except Exception as _e:
        if request_aborted():
            raise RequestAborted("Subagent cancelled during provider request") from _e
        if (
            not _start_relaxed
            and not strict_request_bounds_active()
            and _uses_openrouter_backend(provider, model_meta)
            and _is_openrouter_no_endpoints_error(_e)
        ):
            _dc_configured = get_config().get_env("OPENROUTER_DATA_COLLECTION", "deny")
            logger.warning(
                "OpenRouter: no endpoints matched the strict constraints "
                "(require_parameters=True + data_collection=%s) for %s — "
                "retrying with only the capability guard dropped (data_collection "
                "stays at its configured default). Set OPENROUTER_PROVIDER_ORDER "
                "or use model@provider to pin a no-training host.",
                _dc_configured,
                model_meta.model,
            )
            raw_response = _chat_create(relaxed_privacy=True)
            _used_relaxed_fallback = True
        else:
            raise
    response = raw_response.parse()
    if isinstance(response, str):
        # A body that isn't JSON, usually a web page at a base URL without /v1.
        raise NotAChatReplyError(
            _describe_non_json_reply(provider, client, raw_response.http_response)
        )
    if _used_relaxed_fallback:
        _remember_openrouter_relaxed(f"{provider}:{model_meta.model}")
    _or_provider = (
        raw_response.headers.get("x-openrouter-provider")
        or _openrouter_provider_from(response)
        if _uses_openrouter_backend(provider, model_meta)
        else None
    )
    _resolved = _make_resolved_model(model, _or_provider) if _or_provider else None
    choice = response.choices[0] if response.choices else None
    cutoff_finish = (
        choice is not None and choice.finish_reason in _CUTOFF_FINISH_REASONS
    )
    native_finish = (getattr(choice, "model_extra", None) or {}).get(
        "native_finish_reason"
    )
    malformed = bool(native_finish) and _is_malformed_finish(str(native_finish))
    # Checked before recording: an empty reply raises EmptyResponseError below.
    has_reply = choice is not None and (
        bool((choice.message.content or "").strip())
        or any(
            getattr(choice.message, field, None)
            for field in ("reasoning_content", "reasoning", "refusal", "tool_calls")
        )
    )
    metadata = _record_usage(
        response.usage,
        model,
        resolved_model=_resolved,
        reasoning_effort=reasoning_effort,
        served_model=served_model_from(response),
        success=choice is not None
        and not cutoff_finish
        and (
            has_reply
            or _empty_stream_ends_turn(
                response.usage,
                model,
                native_finish and str(native_finish),
                received_output=bool(choice.message.content),
            )
        ),
    )
    _warn_if_prompt_was_cut(response.usage, provider, model, messages, tools_dict)
    if choice is None:
        raise ValueError("OpenAI API returned empty choices list")
    if cutoff_finish:
        logger.warning(
            "OpenAI chat response ended with finish_reason=%s; output may be truncated",
            choice.finish_reason,
        )
        metadata = metadata or {"model": model}
        metadata["incomplete"] = True
    result = []
    # Don't gate on finish_reason: some OpenAI-compatible backends return tool
    # calls with finish_reason="stop", and a "tool_calls" response can carry
    # assistant text. Keep both, matching the streaming path.
    if reasoning_content := (
        getattr(choice.message, "reasoning_content", None)
        or getattr(choice.message, "reasoning", None)
    ):
        logger.debug("Reasoning content: %s", reasoning_content)
        result.append(
            f"<think>\n{sanitize_think_delimiters(reasoning_content)}\n</think>\n"
        )
    if choice.message.content:
        result.append(choice.message.content)
    refusal = getattr(choice.message, "refusal", None)
    if isinstance(refusal, str) and refusal:
        result.append(refusal)
    thought_signatures: dict[str, str] = {}
    for tool_call in choice.message.tool_calls or []:
        assert isinstance(tool_call, ChatCompletionMessageToolCall)
        result.append(
            f"@{canonical_tool_name(tool_call.function.name.strip())}({tool_call.id.strip()}): {tool_call.function.arguments}"
        )
        if signature := _gemini_thought_signature(tool_call):
            thought_signatures[tool_call.id.strip()] = signature
    if thought_signatures:
        metadata = metadata or {"model": model}
        metadata["thought_signatures"] = thought_signatures

    if malformed:
        metadata = metadata or {"model": model}
        metadata["native_finish_reason"] = str(native_finish)

    if not result:
        raise EmptyResponseError(choice.finish_reason, metadata)
    return "\n".join(result), metadata


def _gemini_thought_signature(tool_call: Any) -> str | None:
    """Return the opaque thought signature Gemini attaches to a tool call.

    Gemini's OpenAI-compatible API sends it as
    ``extra_content.google.thought_signature`` and requires it back on the
    same call in the next request.
    """
    extra = getattr(tool_call, "extra_content", None)
    google = extra.get("google") if isinstance(extra, dict) else None
    signature = google.get("thought_signature") if isinstance(google, dict) else None
    return signature if isinstance(signature, str) and signature else None


def _request_model(provider: Provider, model_meta: ModelMeta, api_model: str) -> str:
    """Model id to send: ``@provider`` is an OpenRouter suffix, elsewhere ``@`` is part of the id."""
    if _uses_openrouter_backend(provider, model_meta):
        return api_model.split("@")[0]
    return api_model


def _uses_openrouter_backend(provider: Provider, model_meta: ModelMeta) -> bool:
    """Return whether this OpenAI-compatible request routes through OpenRouter."""
    return provider == "openrouter" or (
        provider == "gptme" and model_meta.model.startswith("openrouter/")
    )


def extra_headers(provider: Provider, client: Any = None) -> dict[str, str]:
    """Return extra headers for the OpenAI API based on the model.

    ``client`` is the client the request goes out on. When it points at the
    gptme.ai proxy, the conversation/instance identity headers are added.
    """
    from .llm_gptme import gptme_proxy_headers

    headers: dict[str, str] = {}
    if client is not None:
        headers |= gptme_proxy_headers(getattr(client, "base_url", None))
    if provider == "openrouter":
        # Shows in rankings on openrouter.ai
        headers |= OPENROUTER_APP_HEADERS
    elif provider == "opencode-go":
        from uuid import NAMESPACE_URL, uuid5

        from .. import __version__
        from ..hooks.server_confirm import current_conversation_id
        from ..telemetry import get_conversation_context

        # Compute per request, not on the cached client: server clients serve
        # multiple conversations. Hash identifiers to avoid disclosing log paths.
        conversation = current_conversation_id.get() or get_conversation_context()[0]
        session = (
            str(uuid5(NAMESPACE_URL, f"gptme:opencode-go:{conversation}"))
            if conversation
            else _opencode_go_fallback_session()
        )
        headers |= {
            "User-Agent": f"gptme/{__version__}",
            "x-opencode-session": session,
        }
    return headers


@lru_cache(maxsize=1)
def _opencode_go_fallback_session() -> str:
    """Process-stable identity for one-shot callers without conversation context."""
    from uuid import uuid4

    return str(uuid4())


ENV_THINKING_EFFORT = "GPTME_THINKING_EFFORT"
_OPENROUTER_REASONING_DEFAULT = 20000
# Matches the values OpenRouter's provider routing accepts.
# See: https://openrouter.ai/docs/features/provider-routing#quantization
_VALID_QUANTIZATIONS = {
    "int4",
    "int8",
    "fp4",
    "mxfp4",
    "nvfp4",
    "fp6",
    "fp8",
    "mxfp8",
    "fp16",
    "bf16",
    "fp32",
    "unknown",
}
# OpenAI ``reasoning_effort`` (Chat Completions) / ``reasoning.effort``
# (Responses API). Mirrors the openai SDK's ``ReasoningEffort`` literal; which
# subset a given model accepts is enforced server-side (``none`` needs
# gpt-5.1+, ``xhigh`` gpt-5.2+ / codex-max, ``max`` the pro tier).
_OPENAI_REASONING_EFFORTS = {
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
}
# OpenRouter unified ``reasoning.effort`` levels, translated per upstream.
# See: https://openrouter.ai/docs/use-cases/reasoning-tokens
_OPENROUTER_REASONING_EFFORTS = {
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
}


def _resolve_reasoning_effort(provider: Provider, model_meta: ModelMeta) -> str | None:
    """Return the validated ``GPTME_THINKING_EFFORT`` level for this request, or ``None``.

    ``None`` means the request is left untouched: the env var is unset, the
    provider has no effort parameter, or the model does not support reasoning
    (sending an effort to a non-reasoning model is a 400). The returned level
    is what gets stamped on the message as ``metadata["reasoning_effort"]``.

    Raises ``ValueError`` when the level is not one the provider accepts.
    """
    effort = get_config().get_env(ENV_THINKING_EFFORT)
    minimax_flash = (
        provider == "openrouter"
        and model_meta.model.split("@", 1)[0] == "minimax/minimax-m3.1-flash:free"
    )
    if effort is None:
        # Flash uses adaptive thinking rather than a fixed reasoning-token budget.
        return "max" if minimax_flash else None
    effort = effort.strip().lower()
    if minimax_flash:
        valid_set, label = (
            {"low", "medium", "high", "xhigh", "max"},
            "MiniMax-M3.1-Flash",
        )
    elif is_kimi_k3(model_meta):
        valid_set, label = set(kimi_k3_effort_levels(model_meta)), "Kimi K3"
    elif not model_meta.supports_reasoning:
        return None
    elif provider == "openai":
        valid_set, label = _OPENAI_REASONING_EFFORTS, "OpenAI"
    elif provider == "openrouter":
        valid_set, label = _OPENROUTER_REASONING_EFFORTS, "OpenRouter"
    else:
        return None
    if effort not in valid_set:
        valid = ", ".join(sorted(valid_set))
        raise ValueError(
            f"Invalid {label} reasoning effort: {effort!r}. Must be one of: {valid}."
        )
    return effort


# How long a model stays on relaxed OpenRouter routing after strict routing
# found no endpoint. Bounded so a transient routing outage does not drop the
# require_parameters guard for the rest of a long-lived process.
_OPENROUTER_RELAXED_TTL_S = 600.0
_openrouter_relaxed_until: dict[str, float] = {}
_openrouter_relaxed_lock = Lock()


def _openrouter_relaxed_remembered(key: str) -> bool:
    """Return True if strict routing recently found no endpoint for ``key``.

    ``key`` is ``"{provider}:{model}"``: a proxy's allowlist (e.g. gptme.ai)
    must not relax routing for the same model on direct OpenRouter.

    Without this, every request to such a model pays one failed strict
    attempt before the relaxed retry succeeds (~3 s per turn observed on
    gptme.ai for Sonnet 5.5 under its provider allowlist).
    """
    with _openrouter_relaxed_lock:
        until = _openrouter_relaxed_until.get(key)
        if until is None:
            return False
        if time.monotonic() >= until:
            _openrouter_relaxed_until.pop(key, None)
            return False
        return True


def _remember_openrouter_relaxed(key: str) -> None:
    with _openrouter_relaxed_lock:
        now = time.monotonic()
        # Drop expired entries so one-off model ids cannot accumulate forever.
        for stale in [
            k for k, until in _openrouter_relaxed_until.items() if now >= until
        ]:
            del _openrouter_relaxed_until[stale]
        _openrouter_relaxed_until[key] = now + _OPENROUTER_RELAXED_TTL_S


def _is_openrouter_no_endpoints_error(e: Exception) -> bool:
    """Return True when OpenRouter reports no provider matched the constraints.

    OpenRouter returns a 4xx (404 "No endpoints found", or 400 in some routing
    configurations) when the combination of provider preferences
    (data_collection, require_parameters, provider order, etc.) eliminates every
    available host.  Matching both 404 and 400 covers the range documented in
    the original code comment (the triple constraint "eliminates all available
    providers and causes 400 errors").  The message check keeps this distinct
    from a genuine model-not-found or other 4xx error.
    """
    from openai import APIStatusError  # fmt: skip

    if not isinstance(e, APIStatusError) or e.status_code not in (400, 404):
        return False
    error_text = " ".join(
        [
            str(getattr(e, "message", "")),
            str(e.body) if e.body else "",
            str(e),
        ]
    ).lower()
    return "no endpoints" in error_text or "no providers" in error_text


def extra_body(
    provider: Provider,
    model_meta: ModelMeta,
    max_tokens: int | None = None,
    relaxed_privacy: bool = False,
    provider_ignore: list[str] | None = None,
) -> dict[str, Any]:
    """Return extra body for the OpenAI API based on the model.

    ``relaxed_privacy=True`` drops the ``require_parameters`` capability guard
    (routing to providers that may not support every request parameter) as a
    one-shot fallback when the strict defaults cause a 404 "No endpoints found"
    error.  The deny-by-default ``data_collection`` policy is **preserved** even
    in the relaxed path — prompts are never silently routed to a training host.
    Relaxing ``data_collection`` requires an explicit
    ``OPENROUTER_DATA_COLLECTION`` override, which is honoured in both modes.
    """
    body: dict[str, Any] = {}
    _maybe_apply_verbosity(body, model_meta)
    effort = _resolve_reasoning_effort(provider, model_meta)
    if effort is not None and provider in ("openai", "moonshot"):
        # Chat Completions parameter (OpenAI reasoning models, Kimi K3).
        # The Responses API path sets ``reasoning.effort`` in chat()/stream().
        body["reasoning_effort"] = effort
    if _uses_openrouter_backend(provider, model_meta):
        # Enable detailed usage info including cached tokens
        # See: https://openrouter.ai/docs/guides/usage-accounting
        body["usage"] = {"include": True}
        if model_meta.supports_reasoning and effort is not None:
            # Named effort replaces the fixed token budget; OpenRouter derives
            # the budget from max_tokens per upstream provider.
            body["reasoning"] = {"effort": effort}
        elif model_meta.supports_reasoning:
            reasoning_budget = _OPENROUTER_REASONING_DEFAULT
            if max_tokens is not None:
                available = max_tokens - _MIN_RESPONSE_TOKENS
                if available <= 0:
                    # Not enough room for reasoning AND a useful response
                    logger.warning(
                        "max_tokens=%d is too small to accommodate reasoning tokens "
                        "and a useful response (min %d tokens); "
                        "disabling OpenRouter extended reasoning.",
                        max_tokens,
                        _MIN_RESPONSE_TOKENS,
                    )
                    reasoning_budget = 0
                elif available < reasoning_budget:
                    logger.debug(
                        "max_tokens=%d cannot accommodate reasoning_budget=%d; "
                        "reducing to %d (reserving %d tokens for response).",
                        max_tokens,
                        reasoning_budget,
                        available,
                        _MIN_RESPONSE_TOKENS,
                    )
                    reasoning_budget = available
            if reasoning_budget > 0:
                body["reasoning"] = {"enabled": True, "max_tokens": reasoning_budget}
        # Provider routing preferences
        # See: https://openrouter.ai/docs/provider-routing
        provider_prefs: dict[str, Any] = {}

        # ``model@a,b`` pins an ordered allowlist: OpenRouter tries ``a``,
        # falls back to ``b`` on a 429/5xx, and never leaves the list. With no
        # pin, OPENROUTER_PROVIDER_ORDER supplies the same list for every
        # request (a default allowlist of vetted subproviders).
        provider_order = _parse_provider_list(
            model_meta.model.split("@", 1)[1] if "@" in model_meta.model else None
        ) or _parse_provider_list(get_config().get_env("OPENROUTER_PROVIDER_ORDER"))
        if provider_order:
            provider_prefs["order"] = provider_order
            provider_prefs["allow_fallbacks"] = False

        if not relaxed_privacy:
            # Ensure routed provider supports all request parameters (tools,
            # response_format, etc.) — prevents silent failures when OpenRouter
            # falls back to a provider that doesn't support function calling.
            # Sent for all models including reasoning models: as of 2026-09-09,
            # 20+ hosts of common reasoning models (DeepSeek V4, GLM-5.3, etc.)
            # support the reasoning parameter and honour this constraint.
            provider_prefs["require_parameters"] = True

            # Privacy: always default to "deny" so prompts stay off training
            # pipelines.  This applies to reasoning models too — the earlier
            # concern that the triple constraint (require_parameters + reasoning
            # + data_collection=deny) would eliminate all providers no longer
            # holds for current open-weight model hosts (verified 2026-09-09).
            # If a future model has no matching privacy-respecting host,
            # OpenRouter returns 404 "No endpoints found"; gptme catches that
            # and retries once with relaxed_privacy=True (see chat()/stream()).
            data_collection = get_config().get_env("OPENROUTER_DATA_COLLECTION", "deny")
        else:
            # Relaxed fallback: drop only the require_parameters capability guard.
            # The deny-by-default data_collection policy is PRESERVED so a retry
            # can never silently route prompts to a training host.  To genuinely
            # relax data_collection, the user must set an explicit
            # OPENROUTER_DATA_COLLECTION override (e.g. "allow"), honoured below.
            data_collection = get_config().get_env("OPENROUTER_DATA_COLLECTION", "deny")
        if data_collection:
            provider_prefs["data_collection"] = data_collection

        # Quantization preferences: restrict to specific precision levels.
        # Useful for controlling quality (fp16) or cost (int4/int8).
        # Set via OPENROUTER_QUANTIZATION env var as comma-separated values.
        # See: https://openrouter.ai/docs/provider-routing#quantization
        quantization = get_config().get_env("OPENROUTER_QUANTIZATION")
        if quantization:
            parsed = [q.strip() for q in quantization.split(",") if q.strip()]
            if parsed:
                invalid = [q for q in parsed if q not in _VALID_QUANTIZATIONS]
                if invalid:
                    logger.warning(
                        "Unknown OPENROUTER_QUANTIZATION value(s): %s. Valid values are: %s",
                        ", ".join(invalid),
                        ", ".join(sorted(_VALID_QUANTIZATIONS)),
                    )
                provider_prefs["quantizations"] = parsed

        # Degeneration guard: exclude a previously-degenerate subprovider.
        if provider_ignore:
            provider_prefs["ignore"] = [p.lower() for p in provider_ignore]

        body["provider"] = provider_prefs
    return body


# Chat Completions finish reasons that mean the provider cut the reply off.
_CUTOFF_FINISH_REASONS = frozenset({"length", "content_filter"})


def _subagent_timeout_kwargs(client: Any) -> dict[str, Any]:
    """Return a request timeout only when a subagent deadline is active."""
    if remaining_subagent_timeout() is None:
        return {}
    timeout = subagent_request_timeout(client.timeout)
    assert timeout is not None
    return {"timeout": timeout}


def _stream_responses(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    model_meta: ModelMeta,
    output_schema=None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> Generator[str, None, MessageMetadata | None]:
    """Stream via the OpenAI Responses API (used for GPT-5 class models).

    Convergence note: If the reasoning/wrapping logic here and in
    llm_openai_subscription.py grow further apart, consider merging the
    streaming loop into a shared _stream_responses_events() helper that
    accepts an event iterator.  Both providers use the same Responses API
    SSE event types (output_text.delta, reasoning_text.delta,
    function_call_arguments.delta, output_item.added, completed).  The
    only differences are auth, base URL, and the request body shape —
    all of which are upstream of the event loop.
    """
    from . import _get_base_model, get_provider_from_model  # fmt: skip

    provider = get_provider_from_model(model)
    client = get_client(provider)
    is_proxy = _is_proxy(client)
    base_model = _get_base_model(model)
    api_model = model if is_proxy else base_model
    is_reasoner = model_meta.supports_reasoning

    instructions, input_items, responses_tools = _prepare_messages_for_responses_api(
        messages, model, tools
    )
    text_config = _make_responses_text_config(output_schema, model_meta)
    request_model = _request_model(provider, model_meta, api_model)
    reasoning_scope: str | None = None
    if _supports_encrypted_reasoning(provider, model_meta, client):
        reasoning_scope = _responses_reasoning_scope(provider, client, request_model)
        input_items = with_reasoning(input_items, reasoning_scope)

    kwargs: dict[str, Any] = {
        "model": request_model,
        "input": input_items,
        "store": False,
        "stream": True,
    }
    if reasoning_scope is not None:
        kwargs["include"] = ["reasoning.encrypted_content"]
    if instructions is not None:
        kwargs["instructions"] = instructions
    if responses_tools is not None:
        kwargs["tools"] = responses_tools
    if text_config is not None:
        kwargs["text"] = text_config
    if max_tokens is not None:
        kwargs["max_output_tokens"] = max_tokens
    reasoning_effort = _resolve_reasoning_effort(provider, model_meta)
    if reasoning_effort is not None:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    if not is_reasoner:
        kwargs["temperature"] = _get_temperature(
            provider, model_meta, temperature=temperature
        )
        top_p_value = _get_top_p(provider, model_meta, top_p=top_p)
        if top_p_value is not None:
            kwargs["top_p"] = top_p_value

    captured_metadata: MessageMetadata | None = None
    served_model: str | None = None

    def _capture_model(served: str) -> None:
        # Last non-empty wins; fires before usage on response.completed.
        nonlocal served_model
        served_model = served

    incomplete = False

    def _capture_incomplete() -> None:
        # Fires before usage on response.incomplete.
        nonlocal incomplete
        incomplete = True

    empty_message = False

    def _capture_empty_message() -> None:
        nonlocal empty_message
        empty_message = True

    last_usage: Any = None

    def _capture_usage(usage: Any) -> None:
        nonlocal last_usage
        last_usage = usage

    from .recovery import reserve_recovery_request  # fmt: skip

    phases = ResponsesPhaseCapture()
    reasoning_capture = (
        ReasoningCapture(reasoning_scope) if reasoning_scope is not None else None
    )
    output: list[str] = []
    stream_failed = False
    with bounded_client(client, str(provider)) as send_client:
        reserve_recovery_request()
        stream = _create_responses_with_reasoning_retry(
            send_client,
            kwargs,
            _subagent_timeout_kwargs(send_client),
            reasoning_scope,
            reserve_recovery_request,
        )
        try:
            event_iter: Iterable[Any] = _guarded_stream_iter(
                stream, model=model, provider=provider
            )
            if reasoning_capture is not None:
                event_iter = reasoning_capture.events(event_iter)
            for chunk in _stream_responses_events(
                phases.events(event_iter),
                usage_callback=_capture_usage,
                model_callback=_capture_model,
                incomplete_callback=_capture_incomplete,
                empty_message_callback=_capture_empty_message,
            ):
                output.append(chunk)
                yield chunk
        except Exception:
            stream_failed = True
            raise
        finally:
            # Usage arrives before tool calls and recovered text are yielded, so
            # only now is it known whether the reply is empty. In `finally`
            # because the consumer may close this generator at a tool call.
            try:
                if last_usage is not None:
                    captured_metadata = _record_usage(
                        last_usage,
                        model,
                        reasoning_effort=reasoning_effort,
                        served_model=served_model,
                        success=not stream_failed
                        and not incomplete
                        and (
                            any(chunk.strip() for chunk in output)
                            or _empty_stream_ends_turn(
                                last_usage,
                                model,
                                received_output=bool("".join(output)),
                                empty_message=empty_message,
                            )
                        ),
                    )
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()

    if captured_metadata is None and (
        reasoning_effort is not None or served_model is not None
    ):
        # No usage event arrived; still record what was requested/served.
        captured_metadata = _record_usage(
            None,
            model,
            reasoning_effort=reasoning_effort,
            served_model=served_model,
        )
    if incomplete:
        captured_metadata = cast(
            MessageMetadata,
            {**(captured_metadata or {"model": model}), "incomplete": True},
        )
    if empty_message:
        captured_metadata = cast(
            MessageMetadata,
            {**(captured_metadata or {"model": model}), "empty_message": True},
        )
    return phases.metadata(captured_metadata, "".join(output))


def _reraise_openai_stream_iteration_error(
    exc: BaseException, *, model: str, provider: Provider
) -> NoReturn:
    """Re-raise a chat-stream iterator crash so retry and recovery can see it.

    The openai SDK raises ``IndexError`` (and similar) inside ``Stream.__next__``
    when a provider sends a malformed SSE chunk. That is not an
    ``openai.APIError``, so wrapping it as ``ValueError`` would skip
    ``_handle_openai_transient_error`` and ``is_provider_error()`` — the
    session still dies opaque. Preserve real SDK and httpx/httpx2 errors; convert
    the rest to ``httpx.RemoteProtocolError``.
    """
    from openai import OpenAIError  # fmt: skip

    httpx = importlib.import_module("httpx")
    httpx2 = importlib.import_module("httpx2")
    if isinstance(exc, OpenAIError | httpx.HTTPError | httpx2.HTTPError):
        raise exc
    raise httpx.RemoteProtocolError(
        f"OpenAI stream iteration failed while parsing a chunk from "
        f"{model} (provider={provider}): {exc!r}"
    ) from exc


def _guarded_stream_iter(
    source: Iterable[Any], *, model: str, provider: Provider
) -> Generator[Any, None, None]:
    """Advance a provider SDK stream, converting parser crashes on ``next()``.

    Only the advance is guarded, never the consumer body, so genuine bugs in
    gptme's own processing stay visible. Shared by the Chat Completions and
    Responses API streams so a malformed SSE event is retryable and classifiable
    on both paths.

    ``iter(source)`` is unguarded on purpose: ``openai.Stream.__iter__`` only
    constructs a generator. Chunk parsing runs in ``Stream.__next__`` /
    ``__stream__``, which is the ``next(iterator)`` call below.
    """
    # Parsing crashes on next(), not on constructing the iterator.
    iterator = iter(source)
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            return
        except Exception as exc:
            _reraise_openai_stream_iteration_error(exc, model=model, provider=provider)
        # Yield is outside the try: a consumer .throw() / yield-from throw-in
        # at this point must stay the original exception, not a protocol error.
        yield item


@retry_generator_on_openai_error()
def stream(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    output_schema=None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    *,
    max_tokens_explicit: bool = False,
) -> Generator[str, None, MessageMetadata | None]:
    # max_tokens_explicit is read from kwargs by _retry_at_affordable_size.
    from . import get_provider_from_model  # fmt: skip

    provider = get_provider_from_model(model)
    with bounded_client(get_client(provider), str(provider)) as client:
        return (
            yield from _stream_with_client(
                client,
                messages,
                model,
                tools,
                output_schema,
                max_tokens,
                temperature,
                top_p,
            )
        )


def _is_malformed_finish(native_finish: str) -> bool:
    """True for provider finish reasons that mean the output was unparseable."""
    return native_finish.upper().startswith("MALFORMED")


def _empty_stream_ends_turn(
    usage: Any,
    model: str,
    native_finish: str | None = None,
    *,
    received_output: bool,
    empty_message: bool = False,
) -> bool:
    """Whether a stream without output is a valid end of turn, not an error.

    Asks recovery's own rules, so telemetry and the error the user sees agree.
    """
    from .recovery import EmptyStreamError, empty_reply_is_final  # fmt: skip

    counts = _extract_usage_token_counts(
        usage, hides_reasoning=model.startswith("gemini/")
    )
    metadata: MessageMetadata = {"model": model, "usage": {}}
    if counts.output_tokens is not None:
        metadata["usage"]["output_tokens"] = counts.output_tokens
    if counts.reasoning_tokens is not None:
        metadata["usage"]["reasoning_tokens"] = counts.reasoning_tokens
    if native_finish and _is_malformed_finish(native_finish):
        metadata["native_finish_reason"] = native_finish
    if empty_message:
        metadata["empty_message"] = True
    return empty_reply_is_final(
        EmptyStreamError(model, metadata, received_output=received_output)
    )


def _should_retry_malformed(
    native_finish: str | None,
    attempt_output: list[bool],
    tools_dict: list[Any] | None,
    optional_kwargs: dict[str, Any],
) -> bool:
    """Retry an empty, malformed tool-calling response with a forced tool call.

    Only when nothing was emitted (the retry replaces the response, it does
    not append to it) and only once (``tool_choice`` not already set).
    """
    return (
        native_finish is not None
        and _is_malformed_finish(native_finish)
        and not attempt_output
        and bool(tools_dict)
        and "tool_choice" not in optional_kwargs
    )


def _stream_with_client(
    client: Any,
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    output_schema=None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> Generator[str, None, MessageMetadata | None]:
    from . import _get_base_model, get_provider_from_model  # fmt: skip
    from .models import get_model  # fmt: skip

    # Variable to capture metadata from usage recording
    captured_metadata: MessageMetadata | None = None

    provider = get_provider_from_model(model)
    is_proxy = _is_proxy(client)

    base_model = _get_base_model(model)
    model_meta = get_model(model)
    is_reasoner = model_meta.supports_reasoning

    # make the model name prefix with the provider if using LLM_PROXY, to make proxy aware of the provider
    api_model = _gptme_api_model(provider, model_meta, is_proxy, model, base_model)

    # Dispatch to Responses API streaming when enabled for GPT-5 class models
    if _should_use_responses_api(provider, model_meta, client):
        captured_metadata = yield from _stream_responses(
            messages,
            model,
            tools,
            model_meta,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        return captured_metadata

    messages_dicts, tools_dict = _prepare_messages_for_api(messages, model, tools)
    response_format = _make_response_format(output_schema)
    # Build optional kwargs to avoid NOT_GIVEN/Omit type mismatch
    optional_kwargs: dict[str, Any] = {}
    if not is_reasoner:
        optional_kwargs["temperature"] = _get_temperature(
            provider, model_meta, temperature=temperature
        )
        top_p_value = _get_top_p(provider, model_meta, top_p=top_p)
        if top_p_value is not None:
            optional_kwargs["top_p"] = top_p_value
    if tools_dict:
        optional_kwargs["tools"] = tools_dict
    if response_format is not None:
        optional_kwargs["response_format"] = response_format
    if max_tokens is not None:
        optional_kwargs[_max_tokens_param_name(provider, api_model)] = max_tokens
    reasoning_effort = _resolve_reasoning_effort(provider, model_meta)

    # Degeneration guard: detect repetition mid-stream and abort the response
    # (or, when retry is enabled on OpenRouter, retry once on a different
    # subprovider).  Active for every OpenAI-compatible backend, including local
    # servers, which can loop until max_tokens; a no-op when the threshold
    # env-var is set to 0/false/off.
    degen_threshold = _degeneration_threshold()
    _degen_enabled = degen_threshold is not None
    # Retrying mid-stream is only safe when nothing has been emitted to the
    # caller yet; opt in with GPTME_DEGENERATION_RETRY=1.
    # Only OpenRouter can fail over to another subprovider, so only it may
    # withhold the stream prefix for a retry.
    _degen_retry_enabled = (
        _degen_enabled
        and _uses_openrouter_backend(provider, model_meta)
        and _degeneration_retry_enabled()
    )
    _degen_data: DegenerationData | None = None
    _ignored_providers: list[str] = []

    def _stream_create(
        relaxed_privacy: bool = False,
        provider_ignore: list[str] | None = None,
    ) -> Any:
        from .recovery import reserve_recovery_request  # fmt: skip

        reserve_recovery_request()
        return client.chat.completions.create(
            model=_request_model(provider, model_meta, api_model),
            messages=cast(list, messages_dicts),
            stream=True,
            extra_headers=extra_headers(provider, client),
            extra_body=extra_body(
                provider,
                model_meta,
                max_tokens=max_tokens,
                relaxed_privacy=relaxed_privacy,
                provider_ignore=provider_ignore,
            ),
            stream_options={"include_usage": True},
            **_subagent_timeout_kwargs(client),
            **optional_kwargs,
        )

    # Model id as the provider reports it on each chunk (last non-empty wins).
    # served_model is declared outside the retry loop so the final value survives.
    served_model: str | None = None

    # Up to one degeneration retry (first attempt only) plus one malformed
    # retry (once, guarded by tool_choice): each gets its own iteration, so
    # a degenerate first attempt cannot use up the forced-tool-call retry.
    cutoff_finish = False
    for _degen_attempt in range(3):
        _is_degen_retry = _degen_attempt > 0
        in_reasoning_block = False
        reasoning_sanitizer = ThinkDelimiterSanitizer()
        stop_reason = None
        _degen_detected = False
        last_usage = None
        stream_failed = False
        thought_signatures: dict[str, str] = {}
        # Continuation chunks carry only the index, not the call id.
        tool_call_ids: dict[int, str] = {}
        # Raw provider finish reason (OpenRouter's native_finish_reason), and
        # whether this attempt produced any text, for the malformed retry.
        native_finish: str | None = None
        attempt_output: list[bool] = []

        _start_relaxed = (
            _uses_openrouter_backend(provider, model_meta)
            and not strict_request_bounds_active()
            and _openrouter_relaxed_remembered(f"{provider}:{model_meta.model}")
        )
        _used_relaxed_fallback = False
        try:
            _stream_obj = _stream_create(
                relaxed_privacy=_start_relaxed, provider_ignore=_ignored_providers
            )
        except Exception as _e:
            if (
                not _start_relaxed
                and not strict_request_bounds_active()
                and _uses_openrouter_backend(provider, model_meta)
                and _is_openrouter_no_endpoints_error(_e)
            ):
                _dc_configured = get_config().get_env(
                    "OPENROUTER_DATA_COLLECTION", "deny"
                )
                logger.warning(
                    "OpenRouter: no endpoints matched the strict constraints "
                    "(require_parameters=True + data_collection=%s) for %s — "
                    "retrying with only the capability guard dropped (data_collection "
                    "stays at its configured default). Set OPENROUTER_PROVIDER_ORDER "
                    "or use model@provider to pin a no-training host.",
                    _dc_configured,
                    model_meta.model,
                )
                _stream_obj = _stream_create(
                    relaxed_privacy=True, provider_ignore=_ignored_providers
                )
                _used_relaxed_fallback = True
            else:
                raise

        # A web page has no events, so the stream would end without a finish
        # reason and be retried for minutes. Say what it is instead.
        _stream_http = getattr(_stream_obj, "response", None)
        if _stream_http is not None and "html" in str(
            _stream_http.headers.get("content-type", "")
        ):
            _stream_obj.close()
            raise NotAChatReplyError(
                _describe_non_json_reply(provider, client, _stream_http)
            )

        # Capture which subprovider OpenRouter actually used before consuming the
        # stream. The x-openrouter-provider header is available on the initial
        # HTTP response (before the stream body starts).
        _or_resolved: str | None = None
        # Set when the header is missing (e.g. behind an OpenAI-compatible proxy):
        # fall back to the ``provider`` field OpenRouter puts in each chunk body.
        _or_provider_from_body = False
        if _uses_openrouter_backend(provider, model_meta):
            try:
                _or_stream_provider = _stream_obj.response.headers.get(
                    "x-openrouter-provider"
                )
            except AttributeError:
                _or_stream_provider = None
            _or_provider_from_body = not _or_stream_provider
            if _or_stream_provider:
                _or_resolved = _make_resolved_model(model, _or_stream_provider)
                captured_metadata = _record_usage(
                    None,
                    model,
                    resolved_model=_or_resolved,
                    reasoning_effort=reasoning_effort,
                )

        # Detect on both attempts.  A retry may not recurse into another retry,
        # but it still must be aborted if it degenerates too.
        # _degen_enabled guarantees degen_threshold is not None; assert to narrow.
        detector: _RepetitionDetector | None = None
        if _degen_enabled:
            assert degen_threshold is not None
            detector = _RepetitionDetector(threshold=degen_threshold)

        # Text withheld while a clean retry is still possible.  Only used when
        # the retry path is enabled; otherwise text streams through unchanged.
        _degen_pending: list[str] = []
        _degen_emitted = False
        # Native syntax must not reach early tool consumers before the provider
        # confirms completion. Buffer everything after the first call for order.
        native_pending: list[str | list[str]] | None = None
        native_arguments: dict[int, list[str]] = {}

        def _emit(
            text: str,
            *,
            _detector: _RepetitionDetector | None = detector,
            _pending: list[str] = _degen_pending,
            _retry_enabled: bool = _degen_retry_enabled,
            _is_retry: bool = _is_degen_retry,
            _output: list[bool] = attempt_output,
        ) -> Iterator[str]:
            """Yield streamed text, withholding the prefix while a retry is live.

            A same-turn retry must not append to text the caller has already
            accumulated, so nothing is emitted until the guard has had its
            earliest chance to trip.  Once that window passes (or on the retry
            attempt itself), text streams through immediately.
            """
            nonlocal _degen_emitted
            if not text:
                return
            # Keep receipt distinct from usable output: whitespace arrives but
            # the reply caller strips it and raises EmptyStreamError.
            _output.append(bool(text.strip()))
            # Consumed synchronously via yield-from within this loop iteration;
            # deliberately read the current buffer, including its later reset.
            if native_pending is not None:  # noqa: B023
                native_pending.append(text)  # noqa: B023
                return
            if not _retry_enabled or _is_retry or _degen_emitted:
                _degen_emitted = True
                yield text
                return
            _pending.append(text)
            # Stream once the guard has had its earliest chance to trip, or
            # once the withheld prefix hits the cap (so a response that never
            # accumulates non-code text cannot stall output indefinitely).
            if (
                _detector is not None
                and _detector.checks_performed >= _detector.trip_count
            ) or sum(len(p) for p in _pending) >= _DEGEN_WITHHOLD_MAX:
                _degen_emitted = True
                yield from _pending
                _pending.clear()

        try:
            for chunk_raw in _guarded_stream_iter(
                _stream_obj, model=model, provider=provider
            ):
                from openai.types.chat import ChatCompletionChunk  # fmt: skip
                from openai.types.chat.chat_completion_chunk import (  # fmt: skip
                    ChoiceDeltaToolCall,
                    ChoiceDeltaToolCallFunction,
                )

                if _or_provider_from_body and (
                    _body_provider := _openrouter_provider_from(chunk_raw)
                ):
                    _or_provider_from_body = False
                    _or_resolved = _make_resolved_model(model, _body_provider)
                    if _or_resolved:
                        if captured_metadata is None:
                            captured_metadata = _record_usage(
                                None,
                                model,
                                resolved_model=_or_resolved,
                                reasoning_effort=reasoning_effort,
                            )
                        else:
                            captured_metadata["resolved_model"] = _or_resolved

                # Cast the chunk to the correct type
                chunk = cast(ChatCompletionChunk, chunk_raw)

                if chunk_served := served_model_from(chunk):
                    served_model = chunk_served

                # Usage is cumulative and some providers (e.g. Gemini's OpenAI-compat
                # endpoint) attach it to every chunk. Keep the latest and record once
                # after the stream, so one response is one request/turn.
                if hasattr(chunk, "usage") and chunk.usage:
                    last_usage = chunk.usage

                if not chunk.choices:
                    continue

                # The relaxed fallback produced a usable chunk: remember it now,
                # not at normal completion. A consumer that stops reading early
                # (gptme-server breaks once a tool call is complete) would
                # otherwise never write the memo, and the next turn would repeat
                # the strict 404.
                if _used_relaxed_fallback:
                    _remember_openrouter_relaxed(f"{provider}:{model_meta.model}")
                    _used_relaxed_fallback = False

                choice = chunk.choices[0]
                if choice.finish_reason is not None:
                    stop_reason = choice.finish_reason
                if native := (getattr(choice, "model_extra", None) or {}).get(
                    "native_finish_reason"
                ):
                    native_finish = str(native)
                delta = choice.delta

                # Handle reasoning content
                # OpenRouter API uses delta.reasoning
                # DeepSeek API uses delta.reasoning_content
                # Feed the detector before emitting so a tripping chunk is not
                # handed to the caller.
                if reasoning_content := (
                    getattr(delta, "reasoning_content", None)
                    or getattr(delta, "reasoning", None)
                ):
                    if detector and detector.feed(reasoning_content):
                        _degen_detected = True
                        break
                    if not in_reasoning_block:
                        yield from _emit("<think>\n")
                        in_reasoning_block = True
                    if cleaned := reasoning_sanitizer.feed(reasoning_content):
                        yield from _emit(cleaned)

                # Some backends (e.g. vLLM-served DeepSeek behind OpenCode Go)
                # send a transition delta carrying the reasoning tail together
                # with the first content or tool-call fragment.  Close the
                # reasoning block before either, so content is not dropped and
                # a tool call is not opened inside <think> (which would later
                # splice "</think>" into its arguments).
                raw_refusal = getattr(delta, "refusal", None)
                refusal = (
                    raw_refusal
                    if isinstance(raw_refusal, str) and raw_refusal
                    else None
                )
                if in_reasoning_block and (
                    delta.content or refusal or delta.tool_calls
                ):
                    if pending := reasoning_sanitizer.flush():
                        yield from _emit(pending)
                    yield from _emit("\n</think>\n\n")
                    in_reasoning_block = False
                    reasoning_sanitizer = ThinkDelimiterSanitizer()

                if delta.content:
                    if detector and detector.feed(delta.content):
                        _degen_detected = True
                        break
                    yield from _emit(delta.content)

                if refusal:
                    if detector and detector.feed(refusal):
                        _degen_detected = True
                        break
                    yield from _emit(refusal)

                # Handle tool calls
                if delta.tool_calls:
                    if native_pending is None:
                        native_pending = []
                    for tool_call in delta.tool_calls:
                        if isinstance(tool_call, ChoiceDeltaToolCall):
                            if tool_call.id:
                                tool_call_ids[tool_call.index] = tool_call.id
                            call_id = tool_call_ids.get(tool_call.index)
                            signature = _gemini_thought_signature(tool_call)
                            if call_id and signature:
                                thought_signatures[call_id] = signature
                        if (
                            isinstance(tool_call, ChoiceDeltaToolCall)
                            and tool_call.function
                        ):
                            func = tool_call.function
                            if isinstance(func, ChoiceDeltaToolCallFunction):
                                parts = native_arguments.get(tool_call.index)
                                if func.name:
                                    yield from _emit(
                                        f"\n@{canonical_tool_name(func.name)}({call_id}): "
                                    )
                                    # Reserve a slot after the header. Parallel calls
                                    # can finish in a different order than they start.
                                    parts = []
                                    native_arguments[tool_call.index] = parts
                                    native_pending.append(parts)
                                if func.arguments:
                                    if parts is None:
                                        yield from _emit(func.arguments)
                                    else:
                                        parts.append(func.arguments)

                # TODO: figure out how to get reasoning summary from OpenAI using Chat Completions API
                # if delta.type == "response.reasoning_summary.delta":
                #     if not in_reasoning_block:
                #         yield "<think>\n"
                #         in_reasoning_block = True
                #     yield delta.text

            if not _degen_detected and stop_reason is None:
                httpx = importlib.import_module("httpx")
                raise httpx.RemoteProtocolError(
                    "OpenAI chat stream ended without terminal finish_reason"
                )

        except GeneratorExit:
            # Close the SDK response even when the caller stops before EOF.
            try:
                _stream_obj.close()
            except Exception:
                logger.debug("Error closing abandoned stream", exc_info=True)
            raise
        except Exception:
            # A provider/transport error mid-stream.
            stream_failed = True
            raise
        finally:
            # A usage-only chunk can follow the choice that reported the cutoff.
            cutoff_finish = stop_reason in _CUTOFF_FINISH_REASONS
            # Record usage even if the consumer closes this generator early
            # (interrupt/break): some providers attach cumulative usage to every
            # chunk, so the latest value still describes the partial response.
            if last_usage is not None:
                captured_metadata = _record_usage(
                    last_usage,
                    model,
                    resolved_model=_or_resolved,
                    reasoning_effort=reasoning_effort,
                    served_model=served_model,
                    success=not stream_failed
                    and not cutoff_finish
                    and (
                        any(attempt_output)
                        or _empty_stream_ends_turn(
                            last_usage,
                            model,
                            native_finish,
                            received_output=bool(attempt_output),
                        )
                    ),
                )
                _warn_if_prompt_was_cut(
                    last_usage, provider, model, messages, tools_dict
                )

        if not _degen_detected and native_pending is not None:
            completed_native = "".join(
                part if isinstance(part, str) else "".join(part)
                for part in native_pending
            )
            native_pending = None
            yield from _emit(completed_native)

        if in_reasoning_block:
            if pending := reasoning_sanitizer.flush():
                yield from _emit(pending)
            yield from _emit("\n</think>\n")
            reasoning_sanitizer = ThinkDelimiterSanitizer()

        logger.debug(f"Stop reason: {stop_reason}")

        if not _degen_detected:
            # Flush anything withheld (short streams may never disarm).
            if _degen_pending:
                _degen_emitted = True
                yield from _degen_pending
                _degen_pending.clear()
            if _should_retry_malformed(
                native_finish, attempt_output, tools_dict, optional_kwargs
            ):
                # Gemini (seen with gemini-4-neon via OpenRouter) can end a
                # tool-calling step with MALFORMED_RESPONSE and no output, and
                # does so deterministically for the same request. Its ANY
                # function-calling mode (tool_choice="required") constrains
                # decoding to valid calls; the response broke while emitting
                # one, so forcing a call keeps the model's intent.
                logger.warning(
                    "%s ended with %s and no output; retrying once with "
                    'tool_choice="required"',
                    model,
                    native_finish,
                )
                optional_kwargs["tool_choice"] = "required"
                captured_metadata = None
                served_model = None
                continue
            if native_finish and _is_malformed_finish(native_finish):
                if captured_metadata is None:
                    captured_metadata = {"model": model}
                captured_metadata["native_finish_reason"] = native_finish
            break  # Normal completion — no retry needed.

        # Degeneration detected.  Close the abandoned stream before deciding
        # whether to retry.
        try:
            _stream_obj.close()
        except Exception:
            logger.debug("Error closing degenerate stream", exc_info=True)

        assert detector is not None
        _raw_or_provider = (
            _or_resolved.split("@", 1)[1]
            if _or_resolved and "@" in _or_resolved
            else None
        )
        # A retry is only safe on the first attempt, when nothing has been
        # emitted to the caller yet and a different subprovider is known.  A
        # degenerate retry is aborted rather than silently accepted or retried
        # recursively.
        can_retry = (
            not _is_degen_retry
            and _degen_retry_enabled
            and not _degen_emitted
            and bool(_raw_or_provider)
        )
        # Preserve the first attempt's event across a retry.  If the retry also
        # degenerates, overwrite it with the terminal failure (retried=False).
        if _degen_data is None or _is_degen_retry:
            _degen_data = DegenerationData(
                provider=_raw_or_provider or "unknown",
                score=detector.score,
                retried=can_retry,
            )
        if can_retry:
            assert _raw_or_provider is not None
            logger.warning(
                "Degeneration detected mid-stream (score=%.2f, provider=%r); "
                "retrying on a different OpenRouter subprovider.",
                detector.score,
                _raw_or_provider,
            )
            _ignored_providers = [_raw_or_provider]
            # Discard the withheld degenerate prefix so the retry starts clean.
            _degen_pending.clear()
            # Reset per-attempt state so the retry starts clean.
            captured_metadata = None
            served_model = None
        else:
            logger.warning(
                "Degeneration detected mid-stream (score=%.2f, provider=%r); "
                "failing response. Set %s=1 to allow a clean retry.",
                detector.score,
                _raw_or_provider,
                _ENV_DEGEN_RETRY,
            )
            # A partial answer is not a successful assistant response: callers
            # must not persist it or execute a truncated tool call.  If output
            # was already streamed, the raised exception is tagged by the caller
            # so higher-level retry logic cannot append another response.
            raise DegenerationDetected(_raw_or_provider, detector.score)

    if captured_metadata is None and (
        reasoning_effort is not None or served_model is not None
    ):
        # No usage chunk arrived; still record what was requested/served.
        captured_metadata = _record_usage(
            None,
            model,
            reasoning_effort=reasoning_effort,
            served_model=served_model,
        )
    elif captured_metadata is not None and served_model is not None:
        # Covers the OpenRouter header-only metadata built before the stream
        # and a usage chunk that arrived before the last model-bearing chunk.
        captured_metadata["served_model"] = served_model

    # Even an empty reply at the token limit is incomplete. Apply this after
    # the metadata fallback so we keep the requested and served model details.
    if cutoff_finish:
        if captured_metadata is None:
            captured_metadata = {"model": model}
        captured_metadata["incomplete"] = True

    if thought_signatures:
        if captured_metadata is None:
            captured_metadata = {"model": model}
        captured_metadata["thought_signatures"] = thought_signatures

    # Attach degeneration info when the guard tripped (``retried`` says whether
    # the response was replaced or truncated).
    if _degen_data is not None:
        if captured_metadata is None:
            captured_metadata = {"model": model}
        captured_metadata["degeneration"] = _degen_data

    # Return the captured metadata (accessible via StopIteration.value)
    return captured_metadata


def _extract_and_strip_reasoning(
    content: str | None,
) -> tuple[str, str]:
    """Extract reasoning from <think>/<thinking> tags and return cleaned content.

    Returns:
        Tuple of (reasoning_content, cleaned_content_without_think_tags)
    """
    if not content:
        return "", ""

    # Extract content from <think>...</think> and <thinking>...</thinking> blocks
    think_matches = re.findall(r"<think>(.*?)</think>", content, flags=re.DOTALL)
    thinking_matches = re.findall(
        r"<thinking>(.*?)</thinking>", content, flags=re.DOTALL
    )
    all_reasoning = think_matches + thinking_matches
    reasoning = (
        "\n".join(r.strip() for r in all_reasoning if r.strip())
        if all_reasoning
        else ""
    )

    # Remove <think> and <thinking> tags from content to prevent duplication
    cleaned_content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL)
    cleaned_content = re.sub(
        r"<thinking>.*?</thinking>\s*", "", cleaned_content, flags=re.DOTALL
    )
    cleaned_content = cleaned_content.strip()

    return reasoning, cleaned_content


def _collect_thought_signatures(messages: Iterable[Message]) -> dict[str, str]:
    """Map tool call_id to its Gemini thought signature across the conversation.

    Later messages win on a reused call_id: Gemini validates signatures on the
    current turn, which is always the latest one.
    """
    signatures: dict[str, str] = {}
    for msg in messages:
        if msg.metadata:
            signatures.update(msg.metadata.get("thought_signatures") or {})
    return signatures


def _handle_tools(
    message_dicts: Iterable[dict],
    thought_signatures: Mapping[str, str] | None = None,
) -> Generator[dict, None, None]:
    # Non-tool system messages between an assistant tool_calls message and the
    # corresponding tool responses break strict APIs like DeepSeek. Buffer them
    # and re-emit after the tool responses are flushed.
    pending_system: list[dict] = []
    pending_tool_call_ids: set[str] = set()
    seen_tool_call_ids: set[str] = set()
    after_tool_calls = False

    for message in message_dicts:
        # Format tool result as expected by the model
        if message["role"] == "system" and "call_id" in message:
            tool_call_id = message["call_id"]
            if tool_call_id not in seen_tool_call_ids:
                # Orphan: a tool result whose call never appeared in a
                # preceding assistant tool_calls list (e.g. an old log where
                # the assistant turn lost the call). Strict providers reject a
                # `tool` message without its `tool_calls` parent, so demote it
                # to plain text instead of poisoning every later request.
                logger.warning(
                    "Orphan tool result for call_id %s (no preceding tool_call); "
                    "sending it as a user message instead of role=tool.",
                    tool_call_id,
                )
                demoted = {k: v for k, v in message.items() if k != "call_id"}
                demoted["role"] = "user"
                if after_tool_calls:
                    pending_system.append(demoted)
                else:
                    for buffered in pending_system:
                        yield buffered
                    pending_system = []
                    yield demoted
                continue
            # Convert system+call_id to tool message (conforms to MessageDict)
            modified_message = dict(message)
            modified_message["role"] = "tool"
            modified_message.pop("call_id")
            modified_message["tool_call_id"] = tool_call_id
            yield modified_message
            pending_tool_call_ids.discard(tool_call_id)
            after_tool_calls = bool(pending_tool_call_ids)
        # Find tool_use occurrences and format them as expected
        elif message["role"] == "assistant":
            # Flush any orphaned buffered system messages before next assistant turn
            for buffered in pending_system:
                yield buffered
            pending_system = []

            modified_message = dict(message)

            content, tool_uses = extract_tool_uses_from_assistant_message(
                message["content"], tool_format_override="tool"
            )

            # Format tool uses for OpenAI API with explicit typing
            tool_calls: list[ToolCall] = [
                cast(
                    ToolCall,
                    {
                        "id": tooluse.call_id or "",
                        "type": "function",
                        "function": cast(
                            ToolCallFunction,
                            {
                                "name": native_tool_name(tooluse.tool),
                                "arguments": json.dumps(tooluse.kwargs or {}),
                            },
                        ),
                    },
                )
                for tooluse in tool_uses
            ]
            for call in tool_calls:
                if signature := (thought_signatures or {}).get(call["id"]):
                    call["extra_content"] = {  # type: ignore[typeddict-unknown-key]
                        "google": {"thought_signature": signature}
                    }

            if content:
                modified_message["content"] = content

            if tool_calls:
                # Clean content property if empty otherwise the call fails
                if not content:
                    del modified_message["content"]
                modified_message["tool_calls"] = tool_calls

            pending_tool_call_ids = {call["id"] for call in tool_calls if call["id"]}
            seen_tool_call_ids |= pending_tool_call_ids
            after_tool_calls = bool(tool_calls)
            yield modified_message
        else:
            if after_tool_calls:
                # Buffer: a non-tool system message between tool_calls and tool
                # responses is an invalid sequence for strict APIs (e.g. DeepSeek)
                pending_system.append(message)
            else:
                # Delay flushing until the tool-response run actually ends. A tool
                # can emit multiple messages with one call ID, and those must stay
                # adjacent so _merge_tool_results_with_same_call_id can merge them.
                for buffered in pending_system:
                    yield buffered
                pending_system = []
                yield message

    # Flush any remaining buffered messages at end of conversation
    for buffered in pending_system:
        yield buffered


def _merge_tool_results_with_same_call_id(
    messages_dicts: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    When we call a tool, this tool can potentially yield multiple messages. However
    the API expect to have only one tool result per tool call. This function tries
    to merge subsequent tool results with the same call ID as expected by
    the API.

    Note: Internally uses MessageDict casts for type clarity during processing.
    """
    messages_new: list[dict[str, Any]] = []

    for message in messages_dicts:
        if messages_new and (
            message["role"] == "tool"
            and messages_new[-1]["role"] == "tool"
            and message.get("tool_call_id") == messages_new[-1].get("tool_call_id")
        ):
            prev_msg = messages_new[-1]
            prev_content = prev_msg.get("content")
            current_content = message.get("content")

            # Ensure both contents are lists of content parts
            if not isinstance(prev_content, list):
                prev_content = [{"type": "text", "text": prev_content or ""}]
            if not isinstance(current_content, list):
                current_content = [{"type": "text", "text": current_content or ""}]

            merged_parts = prev_content + current_content

            # If all parts are plain text, flatten to a single string.
            # Strict providers (e.g. DeepSeek) require tool message content to be a
            # string, not an array, and an array of text parts carries no extra
            # information that a concatenated string doesn't.  Only keep the list
            # form when at least one part is non-text (e.g. an image).
            if all(
                isinstance(p, dict) and p.get("type") == "text" for p in merged_parts
            ):
                merged_content: str | list[dict[str, Any]] = "\n\n".join(
                    p["text"] for p in merged_parts if isinstance(p, dict)
                )
            else:
                merged_content = merged_parts

            # Create merged message (conforms to MessageDict structure)
            messages_new[-1] = {
                "role": "tool",
                "content": merged_content,
                "tool_call_id": prev_msg.get("tool_call_id"),
            }
        else:
            messages_new.append(message)

    return messages_new


def _not_shown_warning(file: Any, model: ModelMeta) -> str:
    """Say why a picture is missing: the model has no vision, or the file is unusable."""
    file = encodable(str(file))
    if not model.supports_vision:
        return f"[WARNING: Model doesn't support viewing file: {file}]"
    return (
        f"[WARNING: Can't show {file}: only local PNG, JPEG, GIF and WebP files "
        "can be viewed. Convert other images to PNG first.]"
    )


def _process_file(msg: dict[str, Any], model: ModelMeta) -> dict[str, Any]:
    """Process remaining file attachments (images only) for non-tool-response messages.

    Text files are already embedded by embed_attached_file_content() in
    prepare_messages(). Only non-text files (images, binaries) remain here.

    For tool response messages (call_id), use _process_msgs which handles
    image forwarding via follow-up user messages.

    Args:
        msg: A message dict (expected to conform to MessageDict structure)
        model: Model metadata for checking vision support

    Returns:
        The processed message dict with files converted to content parts.
        The returned dict conforms to MessageDict structure.
    """
    message_content = msg.get("content")

    # combines a content message with a list of files
    # Note: don't add empty text items — some providers (e.g. Z.AI/GLM) reject them
    content: list[dict[str, Any]] = (
        message_content
        if isinstance(message_content, list)
        else ([{"type": "text", "text": message_content}] if message_content else [])
    )

    has_images = False

    files = msg.pop("files", [])
    for f in files:

        def check_vision():
            return model.supports_vision

        n_parts = len(content)
        result = process_image_file(
            f,
            content,
            max_size_mb=20,
            expand_user=False,
            check_vision_support=check_vision,
        )
        if result is None:
            # A file that is too large or unreadable already got its reason
            if len(content) == n_parts:
                content.append({"type": "text", "text": _not_shown_warning(f, model)})
            continue

        data, media_type = result
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{data}"},
            }
        )
        has_images = True

    msg["content"] = content

    # Images must come from user with openai
    if msg["role"] == "system" and has_images:
        msg["role"] = "user"

    return msg  # Conforms to MessageDict structure


def _process_msgs(
    msgs: Iterable[dict[str, Any]], model: ModelMeta
) -> Iterable[dict[str, Any]]:
    """Process all message file attachments, routing by message type.

    For regular messages: delegates to _process_file to embed images in content.
    For tool response messages (call_id): processes text content normally, then
    forwards any images as a follow-up user message (since OpenAI tool messages
    only support text content, but the model may still benefit from seeing images
    produced by tools like screenshot).

    Args:
        msgs: Iterable of message dicts
        model: Model metadata for checking vision support

    Yields:
        Processed message dicts, with possible extra follow-up user messages.
    """
    for msg in msgs:
        if "call_id" in msg:
            # Extract files before yielding the tool response
            files = msg.pop("files", None) or []
            text = msg.get("content")
            if not isinstance(text, list):
                msg["content"] = [{"type": "text", "text": text}]
            if files and not model.supports_vision:
                # The tool said "Viewing image". Without this the model waits for
                # a picture that never comes, or looks for another way to read it.
                names = ", ".join(str(f) for f in files)
                msg["content"].append(
                    {
                        "type": "text",
                        "text": _not_shown_warning(names, model),
                    }
                )
            yield msg

            # Forward any images as a follow-up user message
            if files and model.supports_vision:
                followup_content: list[dict[str, Any]] = []
                for f in files:
                    n_parts = len(followup_content)
                    result = process_image_file(
                        f,
                        followup_content,
                        max_size_mb=20,
                        expand_user=False,
                        check_vision_support=lambda: model.supports_vision,
                    )
                    if result is None:
                        # A file that is too large or unreadable already got its reason
                        if len(followup_content) == n_parts:
                            followup_content.append(
                                {"type": "text", "text": _not_shown_warning(f, model)}
                            )
                        continue
                    data, media_type = result
                    followup_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{data}"},
                        }
                    )

                if followup_content:
                    yield {"role": "user", "content": followup_content}
        else:
            yield _process_file(msg, model)


def _transform_msgs_for_special_provider(
    messages_dicts: Iterable[dict[str, Any]], model: ModelMeta
) -> Iterable[MessageDict]:
    """Transform message dicts for provider-specific requirements.

    Args:
        messages_dicts: Iterable of message dicts (expected MessageDict structure)
        model: Model metadata for determining transformation rules

    Returns:
        Transformed message dicts conforming to MessageDict type
    """
    # Groq and DeepSeek (including OpenCode Go) require string message content.
    if model.provider in ("groq", "deepseek", "opencode-go"):
        result: list[MessageDict] = []
        for msg in messages_dicts:
            content = msg.get("content")
            is_assistant_tool_call = (
                model.provider in ("deepseek", "opencode-go")
                and msg.get("role") == "assistant"
                and msg.get("tool_calls")
            )
            # In thinking mode, once tools are involved DeepSeek rejects (400) a
            # request where ANY assistant message lacks reasoning_content, including
            # earlier turns that did not call a tool:
            # https://api-docs.deepseek.com/guides/thinking_mode/#tool-calls
            needs_reasoning_content = is_assistant_tool_call or (
                model.provider in ("deepseek", "opencode-go")
                and msg.get("role") == "assistant"
                and model.supports_reasoning
            )
            # Handle messages without content (e.g., tool call messages with no text)
            if content is None:
                # DeepSeek requires reasoning_content on assistant messages (see above)
                # since we don't store reasoning_content in Message objects, add empty field
                if needs_reasoning_content:
                    result.append(cast(MessageDict, {**msg, "reasoning_content": ""}))
                else:
                    result.append(cast(MessageDict, msg))
                continue
            # Handle list content (multi-modal messages)
            if isinstance(content, list):
                text_parts = [
                    part["text"]
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                # Use placeholder if all parts are non-text (e.g., images only)
                text_content = (
                    "\n\n".join(text_parts) if text_parts else "[non-text content]"
                )
                # For DeepSeek thinking models: extract <think> into reasoning_content.
                # deepseek-reasoner embeds reasoning in <think> tags in gptme's log;
                # the API expects it in a separate reasoning_content field.
                if needs_reasoning_content and model.supports_reasoning:
                    reasoning, cleaned = _extract_and_strip_reasoning(text_content)
                    result_msg: dict[str, Any] = {**msg, "reasoning_content": reasoning}
                    if cleaned or not is_assistant_tool_call:
                        result_msg["content"] = cleaned
                    else:
                        result_msg.pop("content", None)
                    result.append(cast(MessageDict, result_msg))
                else:
                    result.append(cast(MessageDict, {**msg, "content": text_content}))
            else:
                # content is a string
                # For DeepSeek thinking models: extract <think> into reasoning_content
                if needs_reasoning_content and model.supports_reasoning:
                    reasoning, cleaned = _extract_and_strip_reasoning(content)
                    result_msg = {**msg, "reasoning_content": reasoning}
                    if cleaned or not is_assistant_tool_call:
                        result_msg["content"] = cleaned
                    else:
                        result_msg.pop("content", None)
                    result.append(cast(MessageDict, result_msg))
                else:
                    result.append(cast(MessageDict, msg))
        return result

    # Reasoning models need the structured field restored from gptme's <think>
    # representation before historical messages go back to the provider.
    # OpenRouter and OpenAI-compatible plugins need it on tool-call turns;
    # K3 requires it on every turn.
    preserve_all_reasoning = is_kimi_k3(model)
    if (
        model.supports_reasoning
        and (model.provider == "openrouter" or is_plugin_provider(model.provider_key))
    ) or preserve_all_reasoning:
        # DeepSeek models routed through OpenRouter also require string (not
        # array) content on tool-result messages — same strictness as direct
        # deepseek provider.  Detected by the OpenRouter model namespace prefix.
        needs_string_tool_content = model.model.startswith("deepseek/")

        openrouter_result: list[MessageDict] = []
        for msg in messages_dicts:
            if (
                msg.get("role") == "assistant"
                and (msg.get("tool_calls") or preserve_all_reasoning)
                and "reasoning_content" not in msg
            ):
                # Extract reasoning and clean content to prevent context duplication
                content = msg.get("content", "")

                # Handle list content (multi-modal messages)
                if isinstance(content, list):
                    # Extract text from list items
                    text_parts = []
                    for item in content:
                        if isinstance(item, str):
                            text_parts.append(item)
                        elif isinstance(item, dict) and item.get("type") == "text":
                            text_parts.append(item.get("text", ""))
                    content = "\n".join(text_parts)

                reasoning, cleaned_content = _extract_and_strip_reasoning(content)
                openrouter_msg: dict[str, Any] = {
                    **msg,
                    "reasoning_content": reasoning,
                }
                if cleaned_content:
                    openrouter_msg["content"] = cleaned_content
                else:
                    # Remove empty content to avoid provider errors (e.g. Z.AI/GLM
                    # rejects messages with empty text content)
                    openrouter_msg.pop("content", None)
                openrouter_result.append(cast(MessageDict, openrouter_msg))
            elif (
                needs_string_tool_content
                and msg.get("role") == "tool"
                and isinstance(msg.get("content"), list)
            ):
                # Flatten array tool-result content to string.
                # _merge_tool_results_with_same_call_id emits list-form content
                # when a tool call yields multiple messages (e.g. stdout + stderr).
                # DeepSeek rejects this with invalid_request; flatten to a plain
                # string here, consistent with how the direct deepseek provider
                # branch handles it above.
                content_list: list[Any] = msg["content"]
                text_parts_tool = [
                    part["text"]
                    for part in content_list
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                flattened = (
                    "\n\n".join(text_parts_tool)
                    if text_parts_tool
                    else "[non-text content]"
                )
                openrouter_result.append(
                    cast(MessageDict, {**msg, "content": flattened})
                )
            else:
                openrouter_result.append(cast(MessageDict, msg))
        return openrouter_result

    # Return as-is with cast for type safety
    return cast(Iterable[MessageDict], messages_dicts)


def _spec2tool(spec: ToolSpec, model: ModelMeta) -> ChatCompletionToolParam:
    name = native_tool_name(spec.name)

    # Prefer a format-specific compact summary verbatim: get_instructions()
    # appends it to the (potentially very long) base instructions, which
    # would exceed the provider-independent description cap and get truncated
    # mid-sentence.
    description = (
        spec.instructions_format.get("tool")
        or spec.get_instructions("tool")
        or spec.desc
        or ""
    )
    description = truncate_tool_description(description, spec.name)

    # Custom providers are OpenAI-compatible and support tools API. Reuse the
    # canonical OPENAI_COMPAT_PROVIDERS set (the same one used to stamp each
    # model's default_tool_format) so the two cannot drift. Every provider in
    # it advertises an OpenAI-compatible function-calling API, so a provider
    # whose models default to the "tool" format must serialize here; otherwise
    # the default crashes with "Provider doesn't support tools API" — which is
    # exactly what gemini, groq, and xai did.
    if (
        model.provider in OPENAI_COMPAT_PROVIDERS
        or is_custom_provider(model.provider_key)
        or is_plugin_provider(model.provider_key)
    ):
        all_required = all(p.required for p in spec.parameters)
        supports_strict = model.supports_strict_tools and all_required
        function_def: dict[str, Any] = {
            "name": name,
            "description": description,
            "parameters": parameters2dict(spec.parameters),
        }
        if supports_strict:
            function_def["strict"] = True
        return cast(
            "ChatCompletionToolParam", {"type": "function", "function": function_def}
        )
    raise ValueError("Provider doesn't support tools API")


# ``lru_cache`` does not remember exceptions, and one run looks up model metadata
# about a dozen times. Without this, each lookup waits for the same failure again.
_CATALOG_RETRY_SECONDS = 60.0
# Holds the last failure only: (url, api_key) -> (retry after, error).
_catalog_failure: dict[tuple[str, str], tuple[float, Exception]] = {}


def forget_catalog_failure() -> None:
    """Let the next OpenRouter model listing try the network again."""
    _catalog_failure.clear()


@lru_cache(maxsize=1)
def get_available_models(provider: Provider) -> list[ModelMeta]:
    """Get available models from a provider."""
    config = get_config()

    # Check for custom provider first (e.g., "ollama" with custom base_url)
    if is_custom_provider(provider):
        custom = next((p for p in config.user.providers if p.name == provider), None)
        if custom:
            # The key a conversation uses, but no placeholder when there is none:
            # a server may list its models without a key and refuse a wrong one.
            api_key = custom.api_key or config.get_env(
                custom.api_key_env or custom.default_api_key_env
            )
            return _get_openai_compatible_models(
                config, provider, custom.base_url, api_key
            )
        # Fall through to local if custom provider not found in config
        return _get_openai_compatible_models(config, provider)

    if provider == "local":
        # The address and key of a conversation: only a server that the user
        # named gets their key.
        base_url = config.get_env("OPENAI_API_BASE") or config.get_env(
            "OPENAI_BASE_URL"
        )
        return _get_openai_compatible_models(
            config,
            provider,
            base_url,
            api_key=config.get_env("OPENAI_API_KEY") if base_url else None,
        )

    if provider == "gptme":
        from .llm_gptme import get_api_key, get_models_url

        return _get_openai_compatible_models(
            config,
            provider,
            base_url=get_models_url(config),
            api_key=get_api_key(config),
        )

    if provider != "openrouter":
        raise ValueError(f"Provider {provider} does not support listing models")

    # Check if we should use the proxy
    proxy_key = config.get_env("LLM_PROXY_API_KEY")
    proxy_url = config.get_env("LLM_PROXY_URL")

    if proxy_key and proxy_url:
        # Use proxy for models endpoint
        # Strip /messages from proxy URL and replace with /models
        api_key = proxy_key
        if proxy_url.endswith("/messages"):
            base_url = proxy_url.rsplit("/messages", 1)[0]
            url = f"{base_url}/models"
        else:
            # Fallback if URL structure is different
            url = f"{proxy_url.rstrip('/')}/models"
        headers = {"x-api-key": api_key}
    else:
        # Direct OpenRouter API call (fallback)
        api_key = config.get_env_required("OPENROUTER_API_KEY")
        url = "https://openrouter.ai/api/v1/models"
        headers = {"Authorization": f"Bearer {api_key}"}

    retry_after, failure = _catalog_failure.get((url, api_key), (0.0, None))
    if failure and time.monotonic() < retry_after:
        # The same error, so callers can still tell a 401 from a timeout. A copy,
        # because raising writes to the exception and callers run in threads.
        raise copy.copy(failure) from None
    forget_catalog_failure()

    try:
        # Short connect timeout: an unreachable host should not stall listing.
        response = requests.get(url, headers=headers, timeout=(3, 30))
        response.raise_for_status()
        data = response.json()

        # Convert raw models to ModelMeta objects
        raw_models = data.get("data", [])
        models = []
        entry_error: Exception | None = None
        for model in raw_models:
            try:
                models.append(openrouter_model_to_modelmeta(model))
            except (
                AttributeError,
                KeyError,
                TypeError,
                ValueError,
                OverflowError,
            ) as e:
                # One entry we cannot read must not hide all the other models.
                logger.debug(f"Skipping unreadable {provider} model {model!r}: {e}")
                entry_error = e
        if entry_error and not models:
            raise entry_error
        if entry_error:
            skipped = len(raw_models) - len(models)
            logger.warning(
                f"Skipped {skipped} unreadable {provider} model(s); "
                f"the rest are listed. Last error: {entry_error}"
            )
        return models
    except Exception as e:
        # Also a catalog entry we cannot read: fetching it again will not help.
        logger.error(f"Failed to retrieve models from {provider}: {e}")
        forget_catalog_failure()
        _catalog_failure[url, api_key] = (
            time.monotonic() + _CATALOG_RETRY_SECONDS,
            copy.copy(e),  # without the traceback, which would keep frames alive
        )
        raise


def _short_request_error(e: requests.RequestException) -> str:
    """Summarize a requests error in a few words instead of urllib3's repr."""
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return f"HTTP {e.response.status_code}"
    if isinstance(e, requests.Timeout):
        return "timed out"
    if isinstance(e, requests.exceptions.SSLError):
        # Keep the certificate reason; it is what the user needs to fix it.
        m = re.search(r"certificate verify failed: ([^('\")]+)", str(e))
        if m:
            return f"SSL certificate verify failed: {m.group(1).strip()}"
        return "SSL error"
    if isinstance(e, requests.ConnectionError):
        m = re.search(r"\[Errno -?\d+\] ([^('\")]+)", str(e))
        return m.group(1).strip() if m else "connection failed"
    return type(e).__name__


def _get_openai_compatible_models(
    config,
    provider_name: str = "local",
    base_url: str | None = None,
    api_key: str | None = None,
) -> list[ModelMeta]:
    """Get models from an OpenAI-compatible provider."""
    # Get base URL from parameter (custom provider) or env var (local provider)
    if base_url is None:
        base_url = config.get_env("OPENAI_BASE_URL", OLLAMA_DEFAULT_BASE_URL)

    try:
        # Below the same address as a conversation: not every server uses /v1, for
        # example https://generativelanguage.googleapis.com/v1beta/openai/. Only an
        # address without any path gets it added.
        models_url = base_url.rstrip("/")
        if not urlsplit(models_url).path:
            models_url += "/v1"
        models_url += "/models"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        # Short connect timeout: an unreachable host should not stall listing.
        response = requests.get(models_url, headers=headers, timeout=(3, 10))
        response.raise_for_status()
        data = response.json()

        # OpenAI-compatible format: {"data": [...], "object": "list"}
        raw_models = data.get("data", [])
        models = []
        entry_error: Exception | None = None
        for model in raw_models:
            try:
                models.append(
                    _openai_compatible_model_to_modelmeta(model, provider_name)
                )
            except (AttributeError, KeyError, TypeError, ValueError) as e:
                # One entry we cannot read must not hide all the other models.
                logger.debug(
                    f"Skipping unreadable {provider_name} model {model!r}: {e}"
                )
                entry_error = e
        if entry_error:
            skipped = len(raw_models) - len(models)
            logger.warning(
                f"Skipped {skipped} unreadable {provider_name} model(s), "
                f"{len(models)} listed. Last error: {entry_error}"
            )
        return models
    except requests.RequestException as e:
        log_fn = logger.debug if provider_name == "local" else logger.warning
        log_fn(f"{provider_name} provider: unavailable ({_short_request_error(e)})")
        # Return empty list instead of raising - local server might not be running
        return []
    except Exception as e:
        log_fn = logger.debug if provider_name == "local" else logger.warning
        log_fn(f"Unexpected error retrieving {provider_name} models: {e}")
        return []


def _positive_int(value: object) -> int | None:
    """Read a positive whole number from an untrusted model listing, else None.

    Some OpenAI-compatible servers send ``32768.0`` or ``"32768"``. Those name a real
    limit, so they are converted. Bools (an int subclass) are not numbers here.
    """
    if (isinstance(value, float) and value.is_integer()) or (
        isinstance(value, str) and re.fullmatch(r"[0-9]{1,18}", value)
    ):
        value = int(value)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _openai_compatible_model_to_modelmeta(
    model_data: dict, provider_name: str
) -> ModelMeta:
    """Convert OpenAI-compatible model data to ModelMeta."""

    model_id = model_data.get("id") or model_data.get("name") or "unknown"

    context = _positive_int(model_data.get("context_length")) or 128_000

    # Use CustomProvider for non-builtin providers, "local" for local provider
    provider: Provider
    if provider_name == "local":
        provider = "local"
    elif provider_name == "gptme":
        provider = "gptme"
    else:
        provider = CustomProvider(provider_name)

    # Detect vision support from architecture/modality info if available
    architecture = model_data.get("architecture") or {}
    input_modalities = architecture.get("input_modalities") or []
    supports_vision = "image" in input_modalities
    if not supports_vision and not input_modalities:
        modality = architecture.get("modality") or ""
        input_side = modality.split("->")[0] if "->" in modality else ""
        supports_vision = "image" in input_side

    max_output = _positive_int(model_data.get("max_completion_tokens"))

    from .models.resolution import _get_custom_provider_config  # fmt: skip

    custom_provider = _get_custom_provider_config(provider_name)
    default_tool_format: Any = "tool"  # pre-existing listing default
    if custom_provider is not None and custom_provider.tool_format:
        default_tool_format = custom_provider.tool_format
    return ModelMeta(
        provider=provider,
        model=model_id,
        context=context,
        max_output=max_output,
        supports_streaming=model_data.get("supports_streaming") is not False,
        supports_vision=supports_vision,
        supports_reasoning=bool(model_data.get("supports_reasoning")),
        supports_mid_system=infer_supports_mid_system(model_id),
        price_input=0,  # pricing unknown for dynamically discovered models
        price_output=0,
        default_tool_format=default_tool_format,  # custom providers are openai-compat
    )


def _per_million(price_per_token: object) -> float:
    """Convert an OpenRouter per-token price to a price per million tokens.

    A negative price is OpenRouter's marker for a variable-priced router model
    (``openrouter/auto`` has ``-1``). Report it as 0 (pricing unknown, like an
    unpriced model) instead of a negative rate that would reach cost
    accounting and the model listing.

    Raises ``ValueError`` for a price that is not a finite number (``NaN``,
    ``1e999``, or one that only overflows after scaling), so the caller skips
    the entry instead of storing ``inf``/``nan`` that would reach cost
    accounting and serialise as the non-standard ``Infinity`` JSON token.
    """
    price = float(price_per_token) * 1_000_000  # type: ignore[arg-type]
    if not math.isfinite(price):
        raise ValueError(f"non-finite OpenRouter price: {price_per_token!r}")
    if price < 0:
        return 0.0
    return price


def openrouter_model_to_modelmeta(model_data: dict) -> ModelMeta:
    """Convert OpenRouter model data to ModelMeta object."""
    pricing = model_data.get("pricing", {})
    price_input = _per_million(pricing.get("prompt", 0))
    price_output = _per_million(pricing.get("completion", 0))
    cache_read = pricing.get("input_cache_read")
    price_cache_read = _per_million(cache_read) if cache_read is not None else None
    # Long-context tiers: OpenRouter bills prompts at or above
    # ``min_prompt_tokens`` at the override rates instead of the base rates.
    price_tiers = tuple(
        sorted(
            (
                PriceTier(
                    min_prompt_tokens=int(tier["min_prompt_tokens"]),
                    price_input=(
                        _per_million(tier["prompt"])
                        if "prompt" in tier
                        else price_input
                    ),
                    price_output=(
                        _per_million(tier["completion"])
                        if "completion" in tier
                        else price_output
                    ),
                    price_cache_read=(
                        _per_million(tier["input_cache_read"])
                        if tier.get("input_cache_read") is not None
                        else None
                    ),
                )
                for tier in pricing.get("overrides") or []
                if tier.get("min_prompt_tokens") is not None
            ),
            key=lambda tier: tier.min_prompt_tokens,
        )
    )
    # Check for vision support: look for "image" in input modalities
    # OpenRouter uses modalities like "text+image->text" (not "vision")
    architecture = model_data.get("architecture", {})
    input_modalities = architecture.get("input_modalities", [])
    vision = "image" in input_modalities
    if not vision and not input_modalities:
        # Fallback: parse input side of modality string (before "->")
        modality = architecture.get("modality", "")
        input_side = modality.split("->")[0] if "->" in modality else ""
        vision = "image" in input_side
    parameters = model_data.get("supported_parameters") or []

    # The Supabase models proxy pre-prefixes IDs (e.g.
    # "openrouter/anthropic/claude-3-5-sonnet") and ModelMeta.full adds the
    # provider prefix again, so strip it there. OpenRouter's own IDs have two
    # parts, and some start with "openrouter/" ("openrouter/free",
    # "openrouter/auto"): keep those, also when another proxy passes them on.
    model_id = model_data.get("id", "")
    if model_id.count("/") > 1:
        model_id = model_id.removeprefix("openrouter/")

    return ModelMeta(
        provider="openrouter",
        model=model_id,
        context=_positive_int(model_data.get("context_length")) or 128_000,
        max_output=_positive_int(model_data.get("max_completion_tokens"))
        or _positive_int(
            (model_data.get("top_provider") or {}).get("max_completion_tokens")
        ),
        supports_streaming=True,  # Most OpenRouter models support streaming
        supports_vision=vision,
        supports_reasoning="reasoning" in parameters
        and "include_reasoning" in parameters,
        supports_parallel_tool_calls="parallel_tool_calls" in parameters,
        price_input=price_input,
        price_output=price_output,
        price_cache_read=price_cache_read,
        price_tiers=price_tiers,
        default_tool_format="tool",  # openai-compat route dialect
    )


def _prepare_messages_for_api(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
) -> tuple[list[MessageDict], list[ChatCompletionToolParam] | None]:
    """Prepare messages for API call, handling model-specific transformations.

    Returns:
        Tuple of (messages as MessageDict list, tools if provided)
    """
    from .models import get_model  # fmt: skip

    model_meta = get_model(model)
    # Collect before the prep passes below, which may merge messages and their metadata.
    thought_signatures = (
        _collect_thought_signatures(messages)
        if model_meta.provider == "gemini"
        else None
    )

    # The Responses route sends this note too. Only measured on GPT-5 and later.
    if _GPT5_PLUS_RE.match(model_meta.model.rpartition("/")[2]):
        leading = list(takewhile(lambda m: m.role == "system", messages))
        prompt = "\n\n".join(m.content for m in leading)
        if note := text_tool_format_note(tools, prompt):
            # Last, next to the request: in the first message it helped less (9 of 20
            # evals passed, against 29 of 40).
            messages = [*leading, Message("system", note), *messages[len(leading) :]]

    # o1 models need _prep_o1 applied to ALL messages (including first), but no merging
    if any(
        model_meta.model.startswith(om) for om in ["o1", "o3", "o4"]
    ) or model_meta.model.startswith("gpt-5"):
        messages = list(_prep_o1(messages))
    # other reasoning models use deepseek reasoner prep (first message unchanged, then _prep_o1 on rest)
    elif (
        any(
            m in model_meta.model
            for m in [
                "deepseek-reasoner",
                "deepseek-chat",
                "kimi-k2",
                "magistral",
            ]
        )
        or model_meta.supports_reasoning
    ):
        messages = list(_prep_deepseek_reasoner(messages))
    # For models/servers that only accept system messages at the leading position
    # (e.g. Qwen3.5 on vLLM), fold non-leading system messages into user messages.
    # Triggered by ModelMeta.supports_mid_system=False or GPTME_FOLD_SYSTEM_MESSAGES=1.
    # Gemini accepts several system messages but only reads the last one, without
    # an error: the model never saw gptme's instructions.
    if (
        model_meta.provider == "gemini"
        or not model_meta.supports_mid_system
        or os.environ.get("GPTME_FOLD_SYSTEM_MESSAGES") == "1"
    ):
        messages = list(_fold_mid_system(messages, fold_tool_results=not tools))

    # Process message dicts - _process_msgs handles both regular and tool response messages
    # For tool responses with images, it emits a follow-up user message
    messages_dicts: Iterable[dict[str, Any]] = _process_msgs(
        msgs2dicts(messages), model_meta
    )

    tools_dict = [_spec2tool(tool, model_meta) for tool in tools] if tools else None

    if tools_dict is not None:
        messages_dicts = _merge_tool_results_with_same_call_id(
            _handle_tools(messages_dicts, thought_signatures)
        )

    # Transform returns MessageDict-typed messages
    typed_messages = _transform_msgs_for_special_provider(messages_dicts, model_meta)

    messages_list: list[MessageDict] = list(typed_messages)

    # Apply cache control for Anthropic models on OpenRouter
    if model.startswith("openrouter/anthropic/"):
        # apply_cache_control uses dict[Any, Any] internally, cast at boundary
        cache_result, _ = apply_cache_control(cast(list[dict[str, Any]], messages_list))
        messages_list = cast(list[MessageDict], cache_result)

    return messages_list, tools_dict
