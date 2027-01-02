import logging
import re
import shutil
import sys
import time
from collections.abc import Callable, Generator, Iterator
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from rich import print as rprint
from rich.highlighter import ReprHighlighter
from rich.text import Text

from ..config import Config, get_config
from ..constants import prompt_assistant
from ..message import (
    Message,
    MessageMetadata,
    MessageTimings,
    format_msgs,
    is_output_json,
    is_output_quiet,
    len_tokens,
)
from ..telemetry import trace_function
from ..tools import ToolSpec, ToolUse, get_tool_format
from ..util import console
from ..util.terminal import reply_line_done, reply_wrote, strip_escape_sequences
from ..util.tool_display import ToolCallDisplay, ToolCodeDisplay
from ..util.unrun_results import (
    REMOVED_MARKER,
    cut_invented_result,
    cut_marker,
    cut_while_streaming,
)
from ._tool_break import ToolBreakGate
from .dsml import new_dsml_call_lines, normalize_dsml_tool_calls
from .empty_response import EmptyResponseError
from .models import (
    MODELS,
    PROVIDERS_OPENAI,
    CustomProvider,
    ModelMeta,
    Provider,
    get_default_model_summary,
    get_model,
    is_custom_provider,
)
from .provider_plugins import (
    get_plugin_api_keys,
    get_provider_plugin,
    is_plugin_provider,
)
from .utils import encodable_messages

if TYPE_CHECKING:
    from .recovery import EmptyStreamError as EmptyStreamError

logger = logging.getLogger(__name__)
_max_tokens_env_warned = False


def _tooluse_break_check_char(char: str) -> bool:
    """Return whether this character can complete a runnable tool call."""
    current_format = get_tool_format()
    if current_format == "markdown":
        return char == "\n"
    if current_format == "tool":
        return char in {"}", "\n"}
    if current_format == "xml":
        return char in {">", "\n"}
    return char == "\n"


def _drain_toolbreak_stream(stream: "_StreamWithMetadata") -> None:
    """Drain the generator after the reply was ended early, to capture message_delta.

    The reply ends early at a tool call (break_on_tooluse) or before a tool
    result that the model wrote itself.

    When break_on_tooluse fires before message_delta, the output tokens and
    cost ($0.0000) are lost from the per-step breakdown.  Draining the
    remaining generator processes the pending events (including message_delta)
    so the metadata is complete.

    This is safe because after the tool-use break, we discard the drained
    content — it's only the side-effects (metadata capture) we care about.
    For the same reason a connection lost here doesn't cost the reply: nothing
    in the lost part could have changed it (gptme/gptme#8018).
    """
    from .recovery import stream_tail_lost

    discarded = 0
    try:
        while True:
            stream.next_provider_chunk()
            discarded += 1
    except StopIteration as e:
        # Capture the metadata that the provider generator set as its
        # return value (e.g. Anthropic message_delta usage, OpenAI
        # response.completed usage).  This overwrites the partial fallback
        # (message_start only has input/cache counts) so the per-step
        # breakdown shows accurate output tokens and cost.
        if e.value:
            stream.metadata = e.value
    except Exception as e:
        if not stream_tail_lost(e):
            raise
        logger.warning(
            "Connection lost after the end of the reply (%s); keeping the reply."
            " Its token count may be incomplete.",
            type(e).__name__,
        )
    if discarded:
        logger.debug("Drained %d chunks after tool-use break", discarded)


# Cheap/fast default model per provider for first-run / fallback scenarios.
# Azure is intentionally absent: deployments are tenant-specific, so there is
# no universal default — users must supply a full model name.
# Imported by gptme.cli.util and gptme.server.constants to avoid duplication.
PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "anthropic/claude-haiku-5-5",
    "openai": "openai/gpt-6-luna",
    "openrouter": "openrouter/anthropic/claude-haiku-5.5",
    # Not gpt-6-luna: we reach Requesty over Chat Completions, where OpenAI takes
    # tool calls for that model only with reasoning off.
    "requesty": "requesty/anthropic/claude-haiku-5-5",
    "opencode-go": "opencode-go/deepseek-v4.1-flash",
    "gemini": "gemini/gemini-4-hydrogen",
    "groq": "groq/openai/gpt-oss-120b",
    "xai": "xai/grok-4.3",
    "grok-subscription": "grok-subscription/grok-4.7",
    "deepseek": "deepseek/deepseek-flash",
    "moonshot": "moonshot/kimi-k3.1-pro",
}

# Mapping from provider name to the environment variable that holds its API key.
# This is the single source of truth for provider authentication env vars.
PROVIDER_API_KEYS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "requesty": "REQUESTY_API_KEY",
    "opencode-go": "OPENCODE_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "xai": "XAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "azure": "AZURE_OPENAI_API_KEY",
}


# Track subscription provider initialization
_subscription_initialized = False


# PEP 562 lazy attribute resolution for provider-specific functions and error types.
# Preserves `from gptme.llm import init_anthropic` / `EmptyStreamError` for external
# callers without eagerly importing openai/anthropic/httpx at module load time.
_LAZY_PROVIDER_ATTRS = {
    "EmptyStreamError": (".recovery", "EmptyStreamError"),
    "chat_anthropic": (".llm_anthropic", "chat"),
    "stream_anthropic": (".llm_anthropic", "stream"),
    "init_anthropic": (".llm_anthropic", "init"),
    "get_anthropic_client": (".llm_anthropic", "get_client"),
    "chat_openai": (".llm_openai", "chat"),
    "stream_openai": (".llm_openai", "stream"),
    "init_openai": (".llm_openai", "init"),
    "has_openai_client": (".llm_openai", "has_client"),
    "chat_subscription": (".llm_openai_subscription", "chat"),
    "stream_subscription": (".llm_openai_subscription", "stream"),
    "init_subscription": (".llm_openai_subscription", "init"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_PROVIDER_ATTRS:
        from importlib import import_module

        module_name, attr_name = _LAZY_PROVIDER_ATTRS[name]
        module = import_module(module_name, package=__name__)
        attr = getattr(module, attr_name)
        globals()[name] = attr
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def init_llm(provider: Provider):
    """Initialize LLM client for a given provider if not already initialized.

    Args:
        provider: Provider name (built-in or custom)
    """
    global _subscription_initialized
    config = get_config()

    # Provider modules are imported lazily per-branch: each pulls in its SDK
    # (anthropic/openai, several hundred ms), so only the active provider's
    # module should be imported at startup.
    def has_openai_client(p) -> bool:
        from .llm_openai import has_client

        return has_client(p)

    def init_openai(p, conf) -> None:
        from .llm_openai import init

        init(p, conf)

    # Mock provider needs no client/auth — responses are computed in-process.
    if provider == "mock":
        return
    # Check if it's a built-in OpenAI-compatible provider
    if provider in PROVIDERS_OPENAI and not has_openai_client(provider):
        init_openai(provider, config)
    # Check if it's a custom provider (OpenAI-compatible)
    elif is_custom_provider(provider) and not has_openai_client(provider):
        init_openai(provider, config)
    elif provider == "anthropic":
        from .llm_anthropic import get_client as get_anthropic_client
        from .llm_anthropic import init as init_anthropic

        if not get_anthropic_client():
            init_anthropic(config)
    elif provider == "openai-subscription" and not _subscription_initialized:
        from .llm_openai_subscription import init as init_subscription

        _subscription_initialized = init_subscription(config)
    elif (
        plugin := get_provider_plugin(str(provider))
    ) is not None and not has_openai_client(provider):
        if plugin.init is not None:
            plugin.init(config)
            if not has_openai_client(provider):
                raise RuntimeError(
                    f"Plugin {plugin.name!r} init() did not register an "
                    "OpenAI-compatible client. Call "
                    "gptme.llm.llm_openai.init(provider, config) inside init()."
                )
        else:
            # Auto-init as OpenAI-compatible client (handled by llm_openai.init)
            init_openai(provider, config)
    else:
        logger.debug(f"Provider {provider} already initialized or unknown")


def rebuild_client(provider: Provider) -> None:
    """Build the client of a provider with an API key anew, after its key changed.

    ``init_llm`` keeps an existing client, and with it the old key.
    """
    if provider == "anthropic":
        from .llm_anthropic import init as init_anthropic

        init_anthropic(get_config())
    else:
        from .llm_openai import init as init_openai

        init_openai(provider, get_config())


def _get_agent_name(config: Config) -> str | None:
    agent_config = config.chat and config.chat.agent_config
    return agent_config.name if agent_config and agent_config.name else None


# OpenRouter fallback when the model's output limit is unknown, and the floor
# for the metadata-derived default. A partially-spent key that cannot afford
# the reservation is retried once at the affordable size (see
# ``llm_openai.affordable_max_tokens``). Override with GPTME_MAX_TOKENS.
_OPENROUTER_DEFAULT_MAX_TOKENS = 16000

# Ceiling for the metadata-derived default. Fixed, not a function of the
# window: OpenRouter sizes the reasoning budget as a fraction of max_tokens
# when GPTME_THINKING_EFFORT is set, and thinking tokens are billed, so a
# default that grows with the context window would raise the cost of ordinary
# calls. Raise it per user with GPTME_MAX_TOKENS.
_OPENROUTER_MAX_TOKENS_CEILING = 32000


def _openrouter_default_max_tokens(model: str) -> int:
    """Output limit to request on OpenRouter: the model's own, bounded.

    Some models advertise an output limit close to the whole context window
    (DeepSeek V4.1: 384k of 1M; xai/moonshot: all of it). Requesting that
    would leave little room for input, so cap at 1/8 of the window, the same
    bound ``get_context_budget`` uses, without going below the 16k floor, and
    never above ``_OPENROUTER_MAX_TOKENS_CEILING``.
    """
    from .models import get_model  # fmt: skip

    try:
        meta = get_model(model)
    except Exception:
        logger.debug("No metadata for %s; using the default output limit", model)
        return _OPENROUTER_DEFAULT_MAX_TOKENS
    if not meta.max_output:
        return _OPENROUTER_DEFAULT_MAX_TOKENS
    window_cap = max(_OPENROUTER_DEFAULT_MAX_TOKENS, (meta.context or 0) // 8)
    return min(meta.max_output, window_cap, _OPENROUTER_MAX_TOKENS_CEILING)


def _parse_env_max_tokens() -> int | None:
    """Return GPTME_MAX_TOKENS when it is a positive integer."""
    global _max_tokens_env_warned
    raw = get_config().get_env("GPTME_MAX_TOKENS")
    if raw is None or raw == "":
        return None
    try:
        parsed = int(raw)
    except ValueError:
        if not _max_tokens_env_warned:
            logger.warning("Invalid GPTME_MAX_TOKENS value: %r, ignoring", raw)
            _max_tokens_env_warned = True
        return None
    if parsed > 0:
        return parsed
    if not _max_tokens_env_warned:
        logger.warning(
            "GPTME_MAX_TOKENS must be a positive integer, got %r; ignoring",
            raw,
        )
        _max_tokens_env_warned = True
    return None


def _max_tokens_is_explicit(model: str, max_tokens: int | None) -> bool:
    """True when the caller or GPTME_MAX_TOKENS chose the size, not a default.

    Call this on the unresolved ``max_tokens`` argument. After
    ``_resolve_max_tokens`` a default and an explicit size are both ints.
    """
    if max_tokens is not None:
        return True
    provider = get_provider_from_model(model)
    if provider not in ("openrouter", "gptme"):
        return False
    return _parse_env_max_tokens() is not None


def _resolve_max_tokens(model: str, max_tokens: int | None) -> int | None:
    """Apply the GPTME_MAX_TOKENS env override or a sane default for providers that require it.

    OpenRouter gets the model's own output limit, bounded to leave room for
    input (see ``_openrouter_default_max_tokens``). A fixed 16k cap used to
    cut off long replies mid tool call (gptme/gptme#6382). A partially-spent
    key that cannot afford the reservation answers HTTP 402 with the
    affordable size, and the request is retried once at that size when the
    size was a provider default. An explicit ``--max-tokens`` or
    ``GPTME_MAX_TOKENS`` is not lowered (gptme/gptme#6423).

    The gptme cloud provider (Supabase messages function) requires max_tokens
    explicitly — omitting it returns HTTP 400 Field required.
    """

    if max_tokens is not None:
        return max_tokens

    provider = get_provider_from_model(model)

    # Only apply defaults for providers that need them
    if provider not in ("openrouter", "gptme"):
        return None

    env = _parse_env_max_tokens()
    if env is not None:
        return env

    if provider == "openrouter":
        return _openrouter_default_max_tokens(model)

    # provider == "gptme": use max_output from model metadata, with 4096 fallback
    from .models import get_model  # fmt: skip

    model_meta = get_model(model)
    return model_meta.max_output or 4096


# SDK and httpx exceptions are also raised by tools and GENERATION_PRE hooks
# (browser, embeddings, context fetchers). Interactive recovery only kicks in
# when the exception was tagged at the actual provider call inside `reply()`,
# after those hooks have already run. See https://github.com/gptme/gptme/issues/3668
_PROVIDER_ERROR_MODULES = frozenset(
    {"openai", "anthropic", "httpx", "httpx2", "requests"}
)
_LLM_REPLY_ORIGIN_ATTR = "_gptme_from_llm_reply"
_LLM_REPLY_OUTPUT_EMITTED_ATTR = "_gptme_llm_reply_output_emitted"
_LLM_REPLY_VISIBLE_OUTPUT_EMITTED_ATTR = "_gptme_llm_reply_visible_output_emitted"
_LLM_CHUNK_HOOK_EMITTED_ATTR = "_gptme_generation_chunk_hook_emitted"


_CONTEXT_LENGTH_ERROR_CODES = frozenset(
    {
        "context_length_exceeded",
        "context_window_exceeded",
        "request_too_large",
        "exceed_context_size_error",  # llama.cpp
    }
)
_CONTEXT_LENGTH_ERROR_PHRASES = (
    "maximum context length",
    "context length exceeded",
    "context window exceeded",
    "prompt is too long for the model",
    "input is too long for the model",
    "too many input tokens",
    "exceeds the available context size",  # llama.cpp
    "greater than the context length",  # LM Studio
    "exceeded max context length",  # Ollama
    "longer than the maximum model length",  # vLLM
    "longer than the model's context length",  # Together AI
    "exceeds the context window",  # OpenAI
    "exceeds the maximum number of tokens allowed",  # Gemini
    "maximum prompt length is",  # xAI
    "reduce the length of the messages",  # Groq
    "input is too long for requested model",  # Amazon Bedrock
    "exceeded model token limit",  # Kimi
    "context window exceeds limit",  # MiniMax
    "prompt exceeds max length",  # Z.ai
)
# Anthropic's overflow message: "prompt is too long: 208310 tokens > 200000 maximum".
# Matched on the token counts so "prompt is too long: maximum field length ..."
# (a request-shape error) is not treated as context overflow.
_ANTHROPIC_PROMPT_TOO_LONG_RE = re.compile(
    r"prompt is too long: \d+ tokens > \d+ maximum"
)


def mark_llm_reply_origin(
    exc: BaseException,
    *,
    output_emitted: bool = False,
    visible_output_emitted: bool | None = None,
) -> None:
    """Mark an exception as raised from the provider call inside `reply()`.

    Applied after GENERATION_PRE hooks so a hook/tool failure is not treated
    as a recoverable LLM outage. ``output_emitted`` distinguishes atomic
    request failures from streaming failures that already reached a consumer.
    """
    from .recovery import restore_provider_reason  # fmt: skip

    restore_provider_reason(exc)
    setattr(exc, _LLM_REPLY_ORIGIN_ATTR, True)
    setattr(exc, _LLM_REPLY_OUTPUT_EMITTED_ATTR, output_emitted)
    setattr(
        exc,
        _LLM_REPLY_VISIBLE_OUTPUT_EMITTED_ATTR,
        output_emitted if visible_output_emitted is None else visible_output_emitted,
    )


def did_llm_reply_emit_visible_output(exc: BaseException) -> bool:
    """Whether a failing stream already emitted output to a user consumer."""
    return bool(getattr(exc, _LLM_REPLY_VISIBLE_OUTPUT_EMITTED_ATTR, False))


def is_llm_reply_error(e: BaseException) -> bool:
    """Whether an exception deliberately represents a failed LLM reply."""
    if not getattr(e, _LLM_REPLY_ORIGIN_ATTR, False):
        return False
    from .llm_openai import DegenerationDetected, NotAChatReplyError  # fmt: skip
    from .recovery import RecoveryBudgetExceeded

    return is_provider_error(e) or isinstance(
        e, (DegenerationDetected, NotAChatReplyError, RecoveryBudgetExceeded)
    )


def is_provider_error(e: BaseException) -> bool:
    """Whether an exception is a recoverable LLM provider/transport failure.

    Requires the ``_gptme_from_llm_reply`` tag so untagged openai/anthropic/httpx/requests
    errors from tools or hooks still propagate. See gptme/gptme#3668.
    ``requests`` covers openai-subscription (and similar HTTP backends) which do
    not raise SDK types.
    """
    if not getattr(e, _LLM_REPLY_ORIGIN_ATTR, False):
        return False
    modules = {(cls.__module__ or "").split(".", 1)[0] for cls in type(e).__mro__}
    return bool(modules & _PROVIDER_ERROR_MODULES)


def is_context_length_error(e: BaseException) -> bool:
    """Whether a provider call failed because its input exceeded context."""
    if not is_provider_error(e):
        return False

    body = getattr(e, "body", None)
    codes: set[str] = set()
    if isinstance(body, dict):
        candidates: list[object] = [body.get("code"), body.get("type")]
        nested = body.get("error")
        if isinstance(nested, dict):
            candidates.extend((nested.get("code"), nested.get("type")))
        codes = {str(value).lower() for value in candidates if value is not None}
    if codes & _CONTEXT_LENGTH_ERROR_CODES:
        return True

    text = " ".join((str(e), str(body))).lower()
    return any(phrase in text for phrase in _CONTEXT_LENGTH_ERROR_PHRASES) or bool(
        _ANTHROPIC_PROMPT_TOO_LONG_RE.search(text)
    )


@trace_function(name="llm.reply", attributes={"component": "llm"})
def reply(
    messages: list[Message],
    model: str,
    stream: bool = False,
    tools: list[ToolSpec] | None = None,
    workspace: Path | None = None,
    output_schema: type | None = None,
    on_token: Callable[[str], None] | None = None,
    on_thinking: Callable[[bool], None] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_input_bytes: int | None = None,
    max_provider_requests: int | None = None,
) -> Message:
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens}")
    # Trigger GENERATION_PRE hooks and collect context messages
    from ..hooks import HookType, trigger_hook

    context_msgs = list(
        trigger_hook(
            HookType.GENERATION_PRE,
            messages,
            workspace=workspace,
            manager=None,
            model=model,
        )
    )

    from .credential_errors import tag_provider
    from .recovery import check_generation_gate, recover_generation

    # Hooks can be slow: let the caller abort (e.g. on Stop) before any request.
    check_generation_gate()

    # Add context messages for generation (don't modify original messages)
    generation_msgs = list(messages)  # Create a copy
    if context_msgs:
        generation_msgs.extend(context_msgs)

    from .request_limits import request_limits, validate_limits

    validate_limits(
        generation_msgs,
        model,
        max_input_bytes,
        max_provider_requests,
        max_tokens,
        stream=stream,
        tools=tools,
        output_schema=output_schema,
    )

    # The strict request allowance surrounds all attempts, not each replay.
    # Hooks above run once; only provider work below is replayed.
    with request_limits(model, max_input_bytes, max_provider_requests):
        try:
            return recover_generation(
                lambda: _reply_after_hooks(
                    generation_msgs,
                    model,
                    stream,
                    tools,
                    output_schema,
                    on_token,
                    on_thinking,
                    max_tokens,
                    temperature,
                    top_p,
                )
            )
        except Exception as e:
            tag_provider(e, model)
            raise


def _reply_after_hooks(
    generation_msgs: list[Message],
    model: str,
    stream: bool,
    tools: list[ToolSpec] | None,
    output_schema: type | None,
    on_token: Callable[[str], None] | None,
    on_thinking: Callable[[bool], None] | None,
    max_tokens: int | None,
    temperature: float | None,
    top_p: float | None,
) -> Message:
    """Provider call portion of `reply()`, after GENERATION_PRE hooks."""
    init_llm(get_provider_from_model(model))
    config = get_config()
    agent_name = _get_agent_name(config)
    if on_token is not None and not stream:
        logger.warning("on_token callback has no effect when stream=False; ignoring")
    if stream:
        _env_break = config.get_env_bool("GPTME_BREAK_ON_TOOLUSE")
        if _env_break is not None:
            # Explicit env var overrides model-dependent default
            break_on_tooluse = _env_break
        else:
            # Default based on model capability: don't break for models that support
            # emitting multiple tool calls in a single response (e.g. Sonnet 4.6+)
            model_meta = get_model(model)
            break_on_tooluse = not model_meta.supports_parallel_tool_calls
        return _reply_stream(
            generation_msgs,
            model,
            tools,
            break_on_tooluse,
            agent_name=agent_name,
            output_schema=output_schema,
            on_token=on_token,
            on_thinking=on_thinking,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    json_mode = is_output_json()
    if not json_mode and not is_output_quiet():
        rprint(f"{prompt_assistant(agent_name)}: Thinking...", end="\r")
    empty: EmptyResponseError | None = None
    try:
        response, metadata = _chat_complete(
            generation_msgs,
            model,
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    except EmptyResponseError as exc:
        empty = exc
        response, metadata = "", exc.metadata
    except Exception as exc:
        mark_llm_reply_origin(exc)
        raise
    # Recover leaked DSML before the empty check, matching _reply_stream.
    # A markup-only tool call is a real reply; whitespace after recovery is not.
    response = normalize_dsml_tool_calls(response, model=model)
    if not response.strip():
        # As in _reply_stream: an empty reply ends the turn or is an error, and
        # never becomes an empty assistant message.
        from .recovery import EmptyStreamError

        err = EmptyStreamError(model, metadata, received_output=bool(response))
        mark_llm_reply_origin(err)
        raise err from empty
    if (cut := cut_invented_result(response, generation_msgs)) is not None:
        response = cut
        if cut_marker(cut) == REMOVED_MARKER:
            metadata = cast(
                MessageMetadata, {**(metadata or {}), "invented_result_removed": True}
            )
    if not json_mode and not is_output_quiet():
        rprint(" " * shutil.get_terminal_size().columns, end="\r")
        rprint(f"{prompt_assistant(agent_name)}: ", end="")
        display = ToolCallDisplay()
        for part in display.feed(response):
            _print_reply_part(part)
        rprint(Text(display.finish()))
    return Message("assistant", response, metadata=metadata)


def _print_reply_part(part: str | Text | ToolCodeDisplay) -> None:
    """Print a piece of a model reply as it is.

    Reply text is not Rich markup: ``list[int]`` would lose its brackets, ``:bug:``
    would become an emoji, and ``[/x]`` would raise MarkupError and end the session.
    """
    rprint(
        part.render() if isinstance(part, ToolCodeDisplay) else ReprHighlighter()(part),
        end="",
    )


def get_provider_from_model(model: str) -> Provider:
    """Extract provider from fully qualified model name.

    Returns the provider (built-in BuiltinProvider or CustomProvider).
    """
    if "/" not in model:
        raise ValueError(
            f"Model name must be fully qualified with provider prefix: {model}"
        )
    provider_str = model.split("/")[0]

    # Check built-in providers first
    if provider_str in MODELS:
        return cast(Provider, provider_str)

    # Check custom providers from config - wrap in CustomProvider
    if is_custom_provider(provider_str):
        return CustomProvider(provider_str)

    # Check plugin providers - also wrap in CustomProvider so OpenAI routing applies
    if is_plugin_provider(provider_str):
        return CustomProvider(provider_str)

    raise ValueError(f"Unknown provider: {provider_str}")


def _get_base_model(model: str) -> str:
    """Get base model name without provider prefix.

    No alias rewriting here: aliases in MODEL_ALIASES are accepted by the
    providers' APIs (e.g. OpenAI serves gpt-5.6 as gpt-5.6-sol, verified
    2026-07-10), so the requested name is sent as-is. Aliases are resolved
    for metadata lookup only, in models/resolution.py.
    """
    return model.split("/", 1)[1]


def _gptme_backend(model: str) -> tuple[str, str] | None:
    """For a gptme cloud model, return (backend_provider, bare_model).

    gptme cloud models carry their real backend as a prefix in the resolved
    ModelMeta.model (e.g. "anthropic/claude-sonnet-4-6", "openai/gpt-5",
    "openrouter/openai/gpt-5.4"). This recovers that backend so a request can be
    routed through the right SDK. Returns None for non-gptme models or when the
    backend can't be determined (degraded/offline resolution).
    """
    from .models import get_model  # fmt: skip

    if get_provider_from_model(model) != "gptme":
        return None
    meta = get_model(model)
    if str(meta.provider) != "gptme" or "/" not in meta.model:
        return None
    backend, bare = meta.model.split("/", 1)
    if backend not in ("anthropic", "openai", "openrouter"):
        return None
    return backend, bare


@trace_function(name="llm.chat_complete", attributes={"component": "llm"})
def _chat_complete(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    output_schema: type | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> tuple[str, MessageMetadata | None]:
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens}")
    messages = encodable_messages(messages)
    max_tokens_explicit = _max_tokens_is_explicit(model, max_tokens)
    max_tokens = _resolve_max_tokens(model, max_tokens)
    provider = get_provider_from_model(model)

    # Anthropic-backed gptme cloud models must use the Anthropic SDK (native
    # format) — the gateway forwards the body verbatim to Anthropic, which
    # rejects the OpenAI-only `stream_options`. openai/openrouter-backed gptme
    # models stay on the OpenAI path below (the gateway forwards to those APIs,
    # which accept the OpenAI request shape).
    if (backend := _gptme_backend(model)) and backend[0] == "anthropic":
        from .llm_anthropic import chat as chat_anthropic

        return chat_anthropic(
            messages,
            backend[1],
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            via_gptme=True,
        )

    # grok-subscription: refresh the cached OpenAI client only when the
    # access token changed (expired + refreshed). Rebuilding unconditionally
    # on every request opens a new httpx connection pool each turn and never
    # closes the previous one.
    if provider == "grok-subscription":
        from .llm_grok_subscription import GROK_CLIENT_VERSION, GROK_PROXY_URL, get_auth
        from .llm_openai import _init_openai_client, clients

        try:
            auth = get_auth()
            existing = clients.get("grok-subscription")
            cached_key = (
                getattr(existing, "_kwargs", {}).get("api_key")
                if existing is not None
                else None
            )
            if cached_key != auth.access_token:
                _init_openai_client(
                    "grok-subscription",
                    api_key=auth.access_token,
                    base_url=GROK_PROXY_URL,
                    default_headers={"x-grok-client-version": GROK_CLIENT_VERSION},
                )
        except Exception:
            pass  # let chat_openai surface the auth error naturally

    # Custom providers and plugin providers are OpenAI-compatible, route through OpenAI path
    if (
        provider in PROVIDERS_OPENAI
        or is_custom_provider(provider)
        or is_plugin_provider(str(provider))
    ):
        from .llm_openai import chat as chat_openai

        return chat_openai(
            messages,
            model,
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            max_tokens_explicit=max_tokens_explicit,
        )
    if provider == "anthropic":
        from .llm_anthropic import chat as chat_anthropic

        return chat_anthropic(
            messages,
            _get_base_model(model),
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    if provider == "openai-subscription":
        from .llm_openai_subscription import chat_with_metadata

        content, sub_metadata = chat_with_metadata(
            messages, _get_base_model(model), tools, max_tokens=max_tokens
        )
        # Keep what the stream recorded (usage, reasoning_effort, served_model)
        # and stamp the full provider-prefixed requested model.
        return content, cast(MessageMetadata, {**(sub_metadata or {}), "model": model})
    if provider == "mock":
        from .llm_mock import chat as chat_mock

        return chat_mock(
            messages,
            model,
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    # Unsupported provider - OpenAI and Anthropic are handled above
    raise ValueError(f"Unsupported provider: {provider}")


class _StreamWithMetadata:
    """Wrapper that captures a generator's return value (metadata).

    Metadata is returned by the provider generator as its return value
    (captured via StopIteration). When the stream is broken early (e.g.
    tool-use detection), we fall back to partial metadata captured from the
    provider's early events (e.g. Anthropic's message_start which carries
    input/cache token counts before the model starts generating).
    """

    def __init__(
        self,
        gen: Generator[str, None, MessageMetadata | None],
        model: str,
        partial: dict | None = None,
    ):
        self.gen = gen
        self.model = model
        self.metadata: MessageMetadata | None = None
        # Optional dict populated by the provider generator with partial usage
        # from early stream events (e.g. message_start).  Used as fallback when
        # the stream is closed before the final usage event arrives.
        self._partial = partial

    def next_provider_chunk(self) -> str:
        """Tag only a provider read, never consumer callbacks or display code."""
        try:
            return next(self.gen)
        except StopIteration:
            raise
        except Exception as exc:
            mark_llm_reply_origin(exc)
            raise

    def __iter__(self) -> Iterator[str]:
        try:
            while True:
                yield self.next_provider_chunk()
        except StopIteration as e:
            if self.metadata is None:
                # Only capture from StopIteration if the drain didn't already
                # set it.  _drain_toolbreak_stream consumes the generator and
                # sets metadata from message_delta / response.completed, but
                # the exhausted generator then raises StopIteration a second
                # time with value=None — don't overwrite the rich metadata.
                self.metadata = e.value
        finally:
            if self.metadata is None:
                # Fall back to partial metadata captured from message_start if
                # the stream was closed before message_delta (break_on_tooluse).
                partial_meta: MessageMetadata | None = (
                    self._partial.get("metadata") if self._partial else None
                )
                self.metadata = partial_meta or {"model": self.model}
            elif "model" not in self.metadata:
                self.metadata["model"] = self.model


@trace_function(name="llm.stream", attributes={"component": "llm"})
def _stream(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    output_schema: type | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> _StreamWithMetadata:
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens}")
    messages = encodable_messages(messages)
    max_tokens_explicit = _max_tokens_is_explicit(model, max_tokens)
    max_tokens = _resolve_max_tokens(model, max_tokens)
    provider = get_provider_from_model(model)

    # Anthropic-backed gptme cloud models use the Anthropic SDK (native format);
    # see the matching note in _chat_complete.
    if (backend := _gptme_backend(model)) and backend[0] == "anthropic":
        from .llm_anthropic import stream as stream_anthropic

        gptme_partial: dict = {}
        gen = stream_anthropic(
            messages,
            backend[1],
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            _partial=gptme_partial,
            via_gptme=True,
        )
        return _StreamWithMetadata(gen, model, partial=gptme_partial)

    # grok-subscription: refresh the cached OpenAI client only when the
    # access token changed (expired + refreshed). Rebuilding unconditionally
    # on every request opens a new httpx connection pool each turn and never
    # closes the previous one.
    if provider == "grok-subscription":
        from .llm_grok_subscription import GROK_CLIENT_VERSION, GROK_PROXY_URL, get_auth
        from .llm_openai import _init_openai_client, clients

        try:
            auth = get_auth()
            existing = clients.get("grok-subscription")
            cached_key = (
                getattr(existing, "_kwargs", {}).get("api_key")
                if existing is not None
                else None
            )
            if cached_key != auth.access_token:
                _init_openai_client(
                    "grok-subscription",
                    api_key=auth.access_token,
                    base_url=GROK_PROXY_URL,
                    default_headers={"x-grok-client-version": GROK_CLIENT_VERSION},
                )
        except Exception:
            pass  # let stream_openai surface the auth error naturally

    # Custom providers and plugin providers are OpenAI-compatible, route through OpenAI path
    if (
        provider in PROVIDERS_OPENAI
        or is_custom_provider(provider)
        or is_plugin_provider(str(provider))
    ):
        from .llm_openai import stream as stream_openai

        gen = stream_openai(
            messages,
            model,
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            max_tokens_explicit=max_tokens_explicit,
        )
        return _StreamWithMetadata(gen, model)
    if provider == "anthropic":
        from .llm_anthropic import stream as stream_anthropic

        # Shared dict: Anthropic generator writes partial usage from
        # message_start; _StreamWithMetadata reads it as a fallback when the
        # stream is closed before message_delta (break_on_tooluse path).
        partial: dict = {}
        gen = stream_anthropic(
            messages,
            _get_base_model(model),
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            _partial=partial,
        )
        return _StreamWithMetadata(gen, model, partial=partial)
    if provider == "openai-subscription":
        from .llm_openai_subscription import stream as stream_subscription

        gen = stream_subscription(
            messages, _get_base_model(model), tools, max_tokens=max_tokens
        )
        return _StreamWithMetadata(gen, model)
    if provider == "mock":
        from .llm_mock import stream as stream_mock

        gen = stream_mock(
            messages,
            model,
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        return _StreamWithMetadata(gen, model)
    # Note: Validation-only fallback for streaming is complex
    # For now, unsupported providers don't support output_schema in streaming mode
    if output_schema is not None:
        logger.warning(
            f"Provider {provider} does not support output_schema in streaming mode"
        )
    raise ValueError(f"Unsupported provider: {provider}")


@trace_function(name="llm.reply_stream", attributes={"component": "llm"})
def _reply_stream(
    messages: list[Message],
    model: str,
    tools: list[ToolSpec] | None,
    break_on_tooluse: bool = True,
    agent_name: str | None = None,
    output_schema: type | None = None,
    on_token: Callable[[str], None] | None = None,
    on_thinking: Callable[[bool], None] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> Message:
    json_mode = is_output_json()
    quiet_mode = is_output_quiet()
    display_enabled = not json_mode and not quiet_mode
    if display_enabled:
        rprint(f"{prompt_assistant(agent_name)}: Thinking...", end="\r")

    def print_clear(length: int = 0):
        if not display_enabled:
            return
        length = length or shutil.get_terminal_size().columns
        rprint("\r" + " " * length, end="\r")

    # Combine the on_token callback (ACP/display) with generation.chunk hooks
    # (e.g. streaming TTS) into a single emitter, so the per-line buffering below
    # runs whenever either consumer is interested — not just when on_token is set.
    from ..hooks import HookType, get_hooks, trigger_hook

    _chunk_hooks_active = bool(get_hooks(HookType.GENERATION_CHUNK))
    emit_active = on_token is not None or _chunk_hooks_active

    chunk_hook_emitted = False
    # Set when the reply was cut where the model wrote a tool result itself.
    invented = False

    def _emit_chunk(text: str) -> None:
        nonlocal chunk_hook_emitted
        if _chunk_hooks_active:
            # TTS and similar hooks cannot roll back their external effects.
            chunk_hook_emitted = True
            for _ in trigger_hook(HookType.GENERATION_CHUNK, chunk=text):
                pass
        if on_token is not None:
            on_token(text)

    output = ""
    tool_break_gate = ToolBreakGate()
    start_time = time.time()
    first_token_time = None
    are_thinking = False
    # Set to True when we detect a closing </think> tag so we can suppress the
    # one trailing blank "\n" that Anthropic always emits after </think>.
    just_closed_thinking = False
    # True while inside a multiline <!-- think-sig: ... --> comment.
    # Only the first line starts with "<!-- think-sig:"; continuation lines and
    # the closing "-->" are also suppressed until the comment ends.
    in_think_sig = False
    # Buffer chars for the current line before forwarding to on_token.
    # Thinking-tag lines are only detectable at the '\n' that closes them, so we
    # must buffer the entire line and then decide whether to emit or suppress it.
    line_buffer: list[str] = []
    # Buffer chars inside thinking blocks for display purposes.
    # We emit per-line rather than per-char so that long think-sig lines (hundreds
    # of base64 chars) never get printed to the terminal: printing char-by-char and
    # then calling print_clear() only erases the current terminal row, leaving
    # already-wrapped rows visible.  By buffering and emitting at the newline we
    # can simply discard think-sig lines without any terminal-clear gymnastics.
    think_display_buffer: list[str] = []
    # Buffer for normal (non-thinking) chars accumulated within a stream chunk.
    # Flushed at chunk boundaries and before each newline.  Reduces rprint() and
    # sys.stdout.flush() calls from O(chars) to O(chunks) — the main source of
    # bursty terminal rendering (gptme/gptme#2717 terminal side).
    normal_display_buffer: list[str] = []
    tool_display = ToolCallDisplay()

    def _display_normal(text: str) -> None:
        for part in tool_display.feed(text):
            _print_reply_part(part)
            if isinstance(part, ToolCodeDisplay):
                reply_line_done()  # renders whole lines
            else:
                reply_wrote(str(part))

    def _flush_normal(keep_fence_prefix: bool = False) -> None:
        """Show buffered normal chars, optionally holding back a fence prefix.

        A line of backticks may still turn out to be the fence of a tool result
        the model is writing itself. Showing it before the cut is decided would
        leave it on screen, so a chunk boundary waits for the next char.
        """
        text = "".join(normal_display_buffer)
        line = text[text.rfind("\n") + 1 :]
        # All backticks, or a fence that has started: it may still be a result.
        if (
            keep_fence_prefix
            and line
            and (not line.strip("`") or line.startswith("```"))
        ):
            normal_display_buffer[:] = list(line)
            text = text[: -len(line)]
            if not text:
                return
        else:
            normal_display_buffer.clear()
        _display_normal(text)

    def _display_thinking(text: str) -> None:
        # Strip the whole line: a sequence spans several characters.
        rprint(Text(strip_escape_sequences(text), style="dim"), end="")

    # Creation can itself send a request (plugin/non-generator adapters).
    try:
        stream = _stream(
            messages,
            model,
            tools,
            output_schema=output_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    except Exception as exc:
        mark_llm_reply_origin(exc)
        raise

    def _chars_with_chunk_end(text_chunks):
        """Yield (char, is_last_in_chunk) — lets the loop flush once per chunk."""
        for chunk in text_chunks:
            n = len(chunk)
            for i, c in enumerate(chunk):
                yield c, i == n - 1

    try:
        for char, _is_chunk_end in _chars_with_chunk_end(stream):
            if not output:  # first character
                first_token_time = time.time()
                print_clear()
                if display_enabled:
                    rprint(f"{prompt_assistant(agent_name)}: \n", end="")

            # The model may start writing a tool result itself: stop before the
            # fence that opens it is shown or emitted (gptme/gptme#6520). A
            # header line above it is out by then; holding every line back until
            # the next one would delay all streaming.
            if (
                char == "\n"
                and (cut := cut_while_streaming(output + char, messages)) is not None
            ):
                output, invented = cut, True
                normal_display_buffer.clear()
                line_buffer.clear()
                think_display_buffer.clear()
                _drain_toolbreak_stream(stream)
                break

            # Capture thinking state before the tag-detection update below so
            # we can tell whether a transition happened at this newline.
            prev_thinking = are_thinking

            # Check for thinking tags before printing a newline
            if char == "\n" or not output:
                last_line = output[output.rfind("\n") + 1 :]
                if last_line.strip():
                    # print(f"(check line: {last_line})", end="")
                    pass

                # Check for opening tag at the end of this line
                if last_line == "<think>" or last_line == "<thinking>":
                    # Print spaces to clear the line (in case chars were
                    # already flushed to the terminal at a chunk boundary).
                    print_clear(len(last_line))
                    # Discard buffered tag chars so they aren't flushed again
                    # at the newline below (mirrors think_display_buffer.clear()
                    # done for the closing tag).
                    normal_display_buffer.clear()
                    # Print styled version
                    if display_enabled:
                        rprint(Text(last_line, style="dim"), end="")
                    are_thinking = True
                    if on_thinking is not None:
                        on_thinking(True)
                # Check for closing tag
                elif last_line == "</think>" or last_line == "</thinking>":
                    # Chars were buffered in think_display_buffer, not printed;
                    # no print_clear needed.
                    think_display_buffer.clear()
                    if display_enabled:
                        rprint(Text(last_line, style="dim"), end="")
                    are_thinking = False
                    if on_thinking is not None:
                        on_thinking(False)
                    in_think_sig = False
                    just_closed_thinking = True
                # Suppress Anthropic think-sig comment from display.
                # The comment can span multiple lines:
                #   <!-- think-sig: base64...   ← first line (starts the comment)
                #   continuation_base64...       ← suppressed by in_think_sig
                #   more_base64... -->           ← last line (ends the comment)
                # The line is still accumulated in `output` so the signature
                # survives message serialisation and API round-tripping.
                elif are_thinking and last_line.startswith("<!-- think-sig:"):
                    in_think_sig = not last_line.endswith("-->")
                    # Chars were buffered in think_display_buffer, not printed;
                    # just discard — no print_clear needed.
                    think_display_buffer.clear()
                    output += char
                    continue
                elif in_think_sig:
                    # Continuation or closing line of a multiline think-sig comment.
                    if last_line.endswith("-->"):
                        in_think_sig = False
                    # in_think_sig chars are suppressed (not buffered), so
                    # think_display_buffer is already empty; clear defensively.
                    think_display_buffer.clear()
                    output += char
                    continue

                # Now print the newline, flushing any buffered content first.
                if display_enabled:
                    if normal_display_buffer:
                        # Flush buffered normal chars before the newline so the
                        # line content appears before the line ending.
                        _display_normal("".join(normal_display_buffer))
                        normal_display_buffer.clear()
                    if think_display_buffer:
                        # Emit the entire buffered line dimly in one shot.
                        _display_thinking("".join(think_display_buffer))
                        think_display_buffer.clear()
                    _display_normal(char)
            else:
                # Print normal characters
                if display_enabled:
                    if in_think_sig:
                        pass  # suppress think-sig comment body chars
                    elif are_thinking:
                        # Buffer instead of printing char-by-char.  Per-char dim
                        # printing causes terminal-wrap issues for long lines
                        # (print_clear only erases the current row, leaving
                        # already-wrapped rows visible when think-sig is detected).
                        think_display_buffer.append(char)
                    else:
                        # Accumulate in normal_display_buffer; flushed at chunk
                        # boundaries and before each newline.  This reduces
                        # rprint() calls from O(chars) to O(chunks).
                        normal_display_buffer.append(char)

            assert len(char) == 1
            output += char

            # Fire token callback (used by ACP path for incremental streaming).
            # We buffer each line and only flush to on_token once we confirm the
            # line is not a thinking-tag delimiter.  This prevents the opening
            # <think> tag characters from leaking to callers before are_thinking
            # flips at the trailing '\n'.
            if emit_active:
                if char == "\n":
                    # A thinking-tag transition happened on this newline when
                    # are_thinking != prev_thinking.  In that case discard the
                    # buffer (tag line itself should not reach the caller).
                    if not are_thinking and not prev_thinking:
                        if line_buffer:
                            # Normal line — emit the whole line as one chunk.
                            _emit_chunk("".join(line_buffer) + "\n")
                        elif just_closed_thinking:
                            # Suppress the one blank "\n" that Anthropic always
                            # emits after "\n</think>\n\n".  Without this guard
                            # ACP clients would receive a spurious leading "\n"
                            # before the first real response character.
                            pass
                        else:
                            # Intentional blank line in response content.
                            _emit_chunk("\n")
                        # Only reset here (inside the normal-line branch), NOT on
                        # the "\n" that triggered the </think> detection — that "\n"
                        # has prev_thinking=True so it skips this block entirely,
                        # keeping just_closed_thinking set for the NEXT newline.
                        just_closed_thinking = False
                    line_buffer.clear()
                elif not are_thinking:
                    # Accumulate non-newline chars; we don't yet know if this
                    # line will turn out to be a thinking-tag opener.
                    line_buffer.append(char)
                # else: are_thinking is True — skip thinking content

            # Flush buffered normal chars and sync stdout once per chunk.
            # Moving flush from O(chars) to O(chunks) eliminates the main source
            # of bursty terminal rendering (per-char syscall overhead).
            if _is_chunk_end and display_enabled:
                if normal_display_buffer:
                    _flush_normal(keep_fence_prefix=True)
                sys.stdout.flush()

            # Trigger tool detection at cheap format-specific breakpoints.
            # Markdown tools need line completion; XML/tool formats can finish
            # before a trailing newline, so waiting only for "\n" can leak
            # extra assistant text past the breakpoint.
            if (
                break_on_tooluse
                and _tooluse_break_check_char(char)
                and tool_break_gate.may_complete(output, char)
            ):
                # TODO: make this more robust/general, maybe with a callback that runs on each char/chunk
                # pause inference on finished code-block, letting user run the command before continuing
                # Use streaming=True to require blank line after code blocks during streaming
                tooluses = [
                    tooluse
                    for tooluse in ToolUse.iter_from_content(output, streaming=True)
                    if tooluse.is_runnable
                ]
                if tooluses:
                    logger.debug("Found tool use, breaking")
                    # Drain remaining stream to capture message_delta (output tokens).
                    # When break_on_tooluse fires before message_delta, the
                    # _StreamWithMetadata fallback only has input/cache counts from
                    # message_start — output tokens and cost are lost.
                    _drain_toolbreak_stream(stream)
                    break

        # Flush any remaining buffered chars (responses that end without a
        # trailing newline, or partial lines left after a break_on_tooluse break).
        if display_enabled and normal_display_buffer:
            _display_normal("".join(normal_display_buffer))
            normal_display_buffer.clear()
        if display_enabled and think_display_buffer:
            _display_thinking("".join(think_display_buffer))
            think_display_buffer.clear()
        if emit_active and line_buffer and not are_thinking:
            _emit_chunk("".join(line_buffer))
            line_buffer.clear()
        before_normalize = output
        output = normalize_dsml_tool_calls(output, get_tool_format(), model=model)
        if output != before_normalize:
            added = new_dsml_call_lines(before_normalize, output)
            if added:
                if display_enabled:
                    _display_normal(f"\n{added}\n")
                if emit_active:
                    _emit_chunk(f"\n{added}\n")
        if not invented and (cut := cut_invented_result(output, messages)) is not None:
            output, invented = cut, True
        if invented:
            if display_enabled:
                rprint(Text(f"\n{cut_marker(output)}"), end="")
            if on_token is not None:
                on_token(f"\n{cut_marker(output)}")

    except Exception as exc:
        setattr(exc, _LLM_CHUNK_HOOK_EMITTED_ATTR, chunk_hook_emitted)
        setattr(exc, _LLM_REPLY_OUTPUT_EMITTED_ATTR, bool(output))
        setattr(
            exc,
            _LLM_REPLY_VISIBLE_OUTPUT_EMITTED_ATTR,
            bool(output) and (display_enabled or emit_active),
        )
        from ._degeneration import DegenerationDetected
        from .partial_reply import attach_partial_reply, partial_reply

        # Only for a failed reply, not for a fault in our own code. Degenerate
        # text is not worth keeping, and could derail the next reply.
        if is_llm_reply_error(exc) and not isinstance(exc, DegenerationDetected):
            attach_partial_reply(
                exc, partial_reply(output, get_tool_format(), stream.metadata)
            )
        raise
    except KeyboardInterrupt as interrupt:
        from .partial_reply import attach_partial_reply, partial_reply
        from .recovery import recovery_active

        # Shared replay is atomic: cancellation never returns a partial Message.
        # The interrupt carries it instead, for the owner of the log to save.
        # Preserve legacy interruption behavior for direct stream callers.
        if recovery_active():
            attach_partial_reply(
                interrupt,
                partial_reply(output, get_tool_format(), stream.metadata),
            )
            raise
        # Flush any chars buffered since the last chunk boundary so the terminal
        # shows everything received before the interrupt.
        if display_enabled and normal_display_buffer:
            _display_normal("".join(normal_display_buffer))
            normal_display_buffer.clear()
        # Flush partial line before the interrupt suffix so callers see the
        # content that was streamed up to the interrupt point.
        if emit_active and line_buffer:
            _emit_chunk("".join(line_buffer))
            line_buffer.clear()
        suffix = "... ^C Interrupted"
        if on_token:
            # Emit as one chunk; ACP batching callback handles downstream chunking.
            # Display/ACP only — not a chunk hook event (don't speak the suffix).
            on_token(suffix)
        # Attach partial LLM timings to stream.metadata *before* constructing
        # the Message — the finally block runs after this return but too late
        # to affect a Message that has already been built from stream.metadata.
        if first_token_time:
            _end = time.time()
            _gen = max(_end - first_token_time, 0.001)
            _timings: MessageTimings = {
                "ttft_ms": round((first_token_time - start_time) * 1000, 1),
                "gen_ms": round(_gen * 1000, 1),
            }
            _meta = dict(stream.metadata) if stream.metadata else {}
            _meta["timings"] = _timings
            stream.metadata = cast(MessageMetadata, _meta)
        return Message("assistant", output + suffix, metadata=stream.metadata)
    finally:
        # Explicitly close the underlying generator to release resources
        # This handles all exit paths: normal completion, KeyboardInterrupt, and tool break
        stream.gen.close()
        if display_enabled:
            if normal_display_buffer:
                _display_normal("".join(normal_display_buffer))
                normal_display_buffer.clear()
            if pending := tool_display.finish():
                rprint(Text(pending), end="")
        print_clear()
        reply_line_done()
        if first_token_time:
            end_time = time.time()
            gen_time = max(
                end_time - first_token_time, 0.001
            )  # Prevent division by zero
            logger.debug(
                f"Generation finished in {end_time - start_time:.1f}s "
                f"(ttft: {first_token_time - start_time:.2f}s, "
                f"gen: {gen_time:.2f}s, "
                f"tok/s: {len_tokens(output, model) / gen_time:.1f})"
            )
            # Attach timing breakdown to message metadata so it is persisted in
            # conversation.jsonl and available for bottleneck analysis.
            # Reuse end_time / gen_time already computed above for the debug log.
            # Skip if already set by the KeyboardInterrupt handler above.
            _existing_meta = dict(stream.metadata) if stream.metadata else {}
            if "timings" not in _existing_meta:
                timings: MessageTimings = {
                    "ttft_ms": round((first_token_time - start_time) * 1000, 1),
                    "gen_ms": round(gen_time * 1000, 1),
                }
                meta = dict(stream.metadata) if stream.metadata else {}
                meta["timings"] = timings
                stream.metadata = cast(MessageMetadata, meta)

    if not output.strip():
        # Normal exhaustion with nothing usable: a zero-chunk stream (observed
        # with positive output usage in metadata) must not become an empty
        # assistant turn. Partial/interrupted output and reasoning-only text
        # are non-empty here and are left alone.
        from .recovery import EmptyStreamError

        err = EmptyStreamError(model, stream.metadata, received_output=bool(output))
        setattr(err, _LLM_CHUNK_HOOK_EMITTED_ATTR, chunk_hook_emitted)
        # Tag here rather than relying on `reply()`'s outer handler: direct
        # `_reply_stream` callers (e.g. the server session-step loop) bypass
        # that handler and would otherwise miss the provider-recovery path.
        mark_llm_reply_origin(
            err,
            output_emitted=bool(output),
            visible_output_emitted=bool(output) and (display_enabled or emit_active),
        )
        raise err

    metadata = stream.metadata
    if invented and cut_marker(output) == REMOVED_MARKER:
        metadata = cast(
            MessageMetadata, {**(metadata or {}), "invented_result_removed": True}
        )
    return Message("assistant", output, metadata=metadata)


@trace_function(name="llm.summarize", attributes={"component": "llm"})
def _summarize_str(content: str, max_tokens: int | None = None) -> str:
    """
    Summarizes a long text using a LLM, with an answer of up to ``max_tokens``.

    To summarize messages or the conversation log,
    use `gptme.tools.summarize` instead (which wraps this).
    """
    messages = [
        Message(
            "system",
            content="You are a helpful assistant that helps summarize messages into bullet format. Dont use any preamble or heading, start directly with a bullet list.",
        ),
        Message("user", content=f"Summarize this:\n{content}"),
    ]

    model = get_default_model_summary()
    if not model:
        raise RuntimeError("No default model set")

    if len_tokens(messages, model.model) > model.context:
        raise ValueError(
            f"Cannot summarize more than {model.context} tokens, got {len_tokens(messages, model.model)}"
        )

    try:
        summary, metadata = _chat_complete(
            messages, model.full, None, max_tokens=max_tokens
        )
    except Exception as e:
        from .credential_errors import tag_provider  # fmt: skip

        # As reply() does, so that describe_provider_failure() can explain it.
        mark_llm_reply_origin(e)
        tag_provider(e, model.full)
        raise
    if metadata and metadata.get("incomplete"):
        raise RuntimeError(
            "Summarization was cut off at the output token limit; retry with "
            "less content or a larger max_tokens"
        )
    if not summary:
        raise RuntimeError("Summarization produced no output")
    logger.debug(
        f"Summarized long output ({len_tokens(content, model.model)} -> {len_tokens(summary, model.model)} tokens): "
        + summary
    )
    return summary


def summarize(msg: str | Message | list[Message], *, whole: bool = False) -> Message:
    """Uses a cheap LLM to summarize long outputs.

    Reads only the first and last 400 words of a long one, or with ``whole`` as
    much as fits the model.
    """
    # construct plaintext from message(s)
    if isinstance(msg, str):
        content = msg
    elif isinstance(msg, Message):
        content = msg.content
    else:
        # Summarization feeds an LLM, not the terminal — use the complete
        # message content, not the reduced/empty terminal-display projection
        # (which deliberately omits content already streamed live).
        content = "\n".join(format_msgs(msg, terminal_projection=False))

    summary = _summarize_whole(content) if whole else _summarize_helper(content)

    # construct message from summary
    content = f"Here's a summary of the conversation:\n{summary}"
    return Message(role="system", content=content)


def _summarize_whole(s: str) -> str:
    """Summarize all of ``s``; if it is too long for the model, say what was left out."""
    model = get_default_model_summary()
    left_out = False
    max_tokens = None
    if model:
        # The rest is for the answer, and for models that count more tokens than we do.
        # Some providers refuse a request when the answer's reserve doesn't fit too.
        answer = _resolve_max_tokens(model.full, None)
        limit = min(model.context * 3 // 4, model.context - (answer or 0) - 1000)
        floor = max(model.context // 8, 50)
        if limit < floor:
            # The default answer leaves less than a useful amount of room for the
            # input: read the floor and ask for a shorter answer, so that both fit.
            limit = floor
            if answer is not None:
                max_tokens = max(model.context - limit - 1000, 256)
        while (tokens := len_tokens(s, model.model)) > limit:
            left_out = True
            keep = max(0, int(len(s) * limit / tokens * 0.48) - 5)
            s = f"{s[:keep]}\n\n[...]\n\n{s[len(s) - keep :]}"
    summary = _summarize_str(s, max_tokens=max_tokens)
    if left_out:
        summary += (
            "\n\n(Only the start and the end were read: the whole is too long "
            "for the model.)"
        )
    return summary


@lru_cache(maxsize=128)
def _summarize_helper(s: str, tok_max_start=400, tok_max_end=400) -> str:
    """
    Helper function for summarizing long outputs.
    Truncates long outputs, then summarizes.
    """
    # Use gpt-4 as default model for summarization helper
    if len_tokens(s, "gpt-4") > tok_max_start + tok_max_end:
        beginning = " ".join(s.split()[:tok_max_start])
        end = " ".join(s.split()[-tok_max_end:])
        summary = _summarize_str(beginning + "\n...\n" + end)
    else:
        summary = _summarize_str(s)
    return summary


def list_available_providers(
    config: Config | None = None,
) -> list[tuple[Provider, str]]:
    """
    List all available providers based on configured API keys or OAuth tokens.

    Args:
        config: Configuration to inspect. Defaults to the current context config.

    Returns:
        List of tuples (provider, auth_source) for configured providers.
        auth_source is an env var name for API key providers, or "oauth" for
        OAuth-based providers like openai-subscription.
    """
    from ..credentials import (
        STORED_CREDENTIALS_SOURCE,
        get_credentials_dir,
        list_stored_credentials,
    )

    config = config or get_config()
    available = []
    seen: set[str] = set()

    for provider, env_var in PROVIDER_API_KEYS.items():
        if config.get_env(env_var):
            available.append((cast(Provider, provider), env_var))
            seen.add(provider)

    for provider, _api_key in list_stored_credentials():
        if provider not in seen:
            available.append((cast(Provider, provider), STORED_CREDENTIALS_SOURCE))
            seen.add(provider)

    # Check OAuth-based providers (no API key, use token file)
    # Note: compute path directly to avoid side-effecting mkdir in _get_token_storage_path()
    _oauth_dir = get_credentials_dir() / "oauth"
    _token_path = _oauth_dir / "openai_subscription.json"
    if _token_path.exists() and "openai-subscription" not in seen:
        available.append((cast(Provider, "openai-subscription"), "oauth"))
        seen.add("openai-subscription")

    # Grok subscription: check both gptme-stored tokens and grok CLI auth file
    _grok_token_path = _oauth_dir / "grok_subscription.json"
    _grok_cli_path = Path.home() / ".grok" / "auth.json"
    if (
        _grok_token_path.exists() or _grok_cli_path.exists()
    ) and "grok-subscription" not in seen:
        available.append((cast(Provider, "grok-subscription"), "oauth"))
        seen.add("grok-subscription")

    # Include plugin providers that have their API key configured
    for plugin_name, env_var in get_plugin_api_keys().items():
        if config.get_env(env_var) and plugin_name not in seen:
            available.append((CustomProvider(plugin_name), env_var))
            seen.add(plugin_name)

    # Note: "mock" is intentionally absent here. It requires no credentials and
    # is always usable when explicitly requested (e.g. "mock/echo"). Surfacing it
    # in credential discovery would make it a candidate for auto-selection in
    # environments with no real API keys, which is not the intended use-case.
    # Users who want mock must specify it explicitly.

    return available


def guess_provider_from_config() -> Provider | None:
    """
    Guess the provider to use from the configuration.
    """
    available = list_available_providers()
    if available:
        provider, _ = available[0]  # Return first available provider
        if not is_output_json():
            console.log(f"Found {provider} API key, using {provider} provider")
        return provider
    return None


def get_model_from_api_key(api_key: str) -> tuple[str, Provider, str] | None:
    """
    Guess the model from the API key prefix.
    """

    if api_key.startswith("sk-ant-"):
        return api_key, "anthropic", "ANTHROPIC_API_KEY"
    if api_key.startswith("sk-or-"):
        return api_key, "openrouter", "OPENROUTER_API_KEY"
    if api_key.startswith("sk-"):
        return api_key, "openai", "OPENAI_API_KEY"
    if api_key.startswith(("AIza", "AQ.")):
        return api_key, "gemini", "GEMINI_API_KEY"
    if api_key.startswith("gsk_"):
        return api_key, "groq", "GROQ_API_KEY"

    return None


def get_available_models(provider: Provider) -> list[ModelMeta]:
    """
    Get available models from a provider.

    Args:
        provider: The provider to get models from

    Returns:
        List of ModelMeta objects

    Raises:
        ValueError: If provider doesn't support listing models
        Exception: If API request fails
    """
    if provider in ("openrouter", "local", "gptme") or is_custom_provider(provider):
        from .llm_openai import get_available_models as get_openai_models

        return get_openai_models(provider)
    raise ValueError(f"Provider {provider} does not support listing models")
