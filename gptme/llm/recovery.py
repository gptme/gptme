"""Bounded replay of an uncommitted LLM generation, never tool execution.

``reply`` is the replay boundary. Direct ``_reply_stream``/``_chat_complete``
callers do not automatically replay. Adapter retry decorators must use
``recovery_active()`` to disable their local retries inside this boundary.
Token callbacks are previews: consumers should bind ``recovery_notifications``
and reset their attempt-local view on each notice. GENERATION_CHUNK hooks may
have irreversible effects (TTS); after invoking one, automatic replay is disabled.
Server session_step uses its own stream loop and is not covered by this boundary.
"""

import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

import httpx

from .constants import OLLAMA_DEFAULT_BASE_URL, parse_api_timeout
from .retry_abort import backoff_wait, current_generation
from .retry_policy import (
    _retry_after_seconds,
    get_max_retries,
    is_quota_exhausted,
    retry_delay_for_error,
)
from .subagent_deadline import remaining_subagent_timeout

if TYPE_CHECKING:
    from ..message import MessageMetadata

logger = logging.getLogger(__name__)
DEFAULT_RECOVERY_SECONDS = 600.0
# ChatGPT bills about 4 output tokens for a message without text. A message that
# billed clearly more has lost its text, even if it was closed properly.
_EMPTY_MESSAGE_MAX_TOKENS = 16
T = TypeVar("T")
# Anthropic error types for HTTP 429/500/529, delivered as SSE error events.
_ANTHROPIC_SSE_TRANSIENT_TYPES = {"rate_limit_error", "api_error", "overloaded_error"}
_TRANSIENT_STREAM_CODES = {
    "server_error",
    "internal_error",
    "internal_server_error",
    "rate_limit_exceeded",
    "rate_limit_error",
    "overloaded_error",
    "server_is_overloaded",
    "service_unavailable",
    "service_unavailable_error",
    "temporarily_unavailable",
    "timeout",
}


class EmptyStreamError(httpx.RemoteProtocolError):
    """A provider stream ended normally without producing any assistant output.

    Subclasses ``RemoteProtocolError`` so it takes the same provider-error
    recovery path as an explicit stream failure (see ``ResponsesStreamError``)
    instead of being persisted as an empty assistant turn that the no-tool
    nudge then treats as a completed reply.
    """

    def __init__(
        self,
        model: str,
        metadata: "MessageMetadata | None",
        *,
        received_output: bool = False,
    ):
        self.model = model
        self.metadata = metadata
        # e.g. Gemini's MALFORMED_RESPONSE: deterministic for the same request,
        # so not worth replaying (see recovery.is_transient_provider_error)
        self.native_finish_reason = (metadata or {}).get("native_finish_reason")
        # Responses API `response.incomplete`: the provider cut the reply off.
        self.incomplete = bool((metadata or {}).get("incomplete"))
        usage = (metadata or {}).get("usage")
        # The provider billed visible (non-reasoning) output that never reached
        # the stream: the zero-chunk glitch, not the model choosing silence.
        # `received_output` guards the converse: a reply that streamed text which
        # strips to nothing (e.g. a billed trailing newline) did arrive, so
        # replaying it only repeats the same blank answer.
        output_tokens = (usage or {}).get("output_tokens")
        reasoning_tokens = (usage or {}).get("reasoning_tokens") or 0
        visible_tokens = (
            output_tokens - reasoning_tokens if isinstance(output_tokens, int) else 0
        )
        # The message did arrive, and there is no text in it.
        self.empty_message = (
            bool((metadata or {}).get("empty_message"))
            and visible_tokens <= _EMPTY_MESSAGE_MAX_TOKENS
        )
        self.lost_output = (
            not received_output and not self.empty_message and visible_tokens > 0
        )
        detail = f" (usage: {usage})" if usage else ""
        if self.native_finish_reason:
            detail += (
                f"; provider finish reason {self.native_finish_reason}: the model's"
                " response could not be parsed, likely a malformed tool call"
            )
        super().__init__(
            f"Provider stream for {model} ended without any output{detail}"
        )

    @property
    def normal_finish(self) -> bool:
        """Whether the provider finished normally (the model chose to say nothing)."""
        return (
            not self.native_finish_reason
            and not self.incomplete
            and not self.lost_output
        )


@dataclass
class RecoveryBudget:
    """One reply's attempt allowance and monotonic replay deadline.

    The deadline bounds starting retries/waits. SDK adapters also cap network
    phase timeouts to the remaining allowance; this is not a wall-clock watchdog
    for a continuously progressing response.

    ``request_timeout`` is a user's ``LLM_API_TIMEOUT`` longer than the default
    allowance. A request admitted before the deadline may take that long.
    """

    max_attempts: int
    deadline: float
    attempts: int = 0
    requests: int = 0
    request_timeout: float | None = None


class RecoveryBudgetExceeded(RuntimeError):
    """An adapter tried to send after its shared allowance/deadline was spent."""


def _budget_error(message: str) -> RecoveryBudgetExceeded:
    from . import mark_llm_reply_origin

    error = RecoveryBudgetExceeded(message)
    mark_llm_reply_origin(error)
    return error


@dataclass(frozen=True)
class RetryNotice:
    """A failed attempt is discarded; the next attempt has not started yet."""

    attempt: int
    max_attempts: int
    error: Exception
    delay: float
    partial_output: bool


_budget: ContextVar[RecoveryBudget | None] = ContextVar(
    "llm_recovery_budget", default=None
)
_recovering: ContextVar[bool] = ContextVar("llm_recovering", default=False)
# Deadline of the enclosing request while an independent scope is active, so an
# auxiliary reply cannot outlive the main request's allowance.
_deadline_cap: ContextVar[float | None] = ContextVar(
    "llm_recovery_deadline_cap", default=None
)
_replay_enabled: ContextVar[bool] = ContextVar("llm_replay_enabled", default=True)
# Set by a caller for whom an empty reply is a legitimate end of turn (see
# chat.step): an EmptyStreamError is then final rather than replayed.
_empty_reply_ends_turn: ContextVar[bool] = ContextVar(
    "llm_empty_reply_ends_turn", default=False
)
_notification: ContextVar[Callable[[RetryNotice], None] | None] = ContextVar(
    "llm_recovery_notification", default=None
)
_adapter_retries: ContextVar[bool] = ContextVar("llm_adapter_retries", default=False)
_generation_gate: ContextVar[Callable[[], None] | None] = ContextVar(
    "llm_generation_gate", default=None
)


@contextmanager
def generation_gate(check: Callable[[], None]) -> Iterator[None]:
    """Run ``check`` in ``reply()`` after GENERATION_PRE hooks, before the request.

    ``check`` raises to abort the generation. Unlike a hook, it cannot be
    skipped by another hook that stops propagation.
    """
    token = _generation_gate.set(check)
    try:
        yield
    finally:
        _generation_gate.reset(token)


def check_generation_gate() -> None:
    """Run the bound generation gate, if any."""
    if check := _generation_gate.get():
        check()


def generation_gate_aborted() -> bool:
    """Return True when the bound gate would abort the generation.

    Lets a retry backoff wait (which cannot raise) react to a Stop instead of
    sleeping out the full delay. The gate's only contract is "raises to abort",
    so any exception it raises means aborted; ``check_generation_gate`` raises
    the same signal again for the caller.

    ``KeyboardInterrupt``/``SystemExit`` are re-raised instead of being folded
    into "aborted": a Ctrl+C during the wait is the CLI's own signal, not a
    Stop, and swallowing it would surface the provider error instead and leave
    queued prompts hanging.
    """
    try:
        check_generation_gate()
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        return True
    return False


def retry_wait_aborted() -> bool:
    """Whether a retry backoff should end: Stop, or a cancelled provider request."""
    from .request_cancel import request_aborted

    return request_aborted() or generation_gate_aborted()


@contextmanager
def recovery_disabled() -> Iterator[None]:
    """Keep request accounting, but forbid replay for non-resettable consumers.

    Bind in the context that actually consumes the generation (e.g. ACP's
    worker thread), not merely around construction of a lazy step iterator.
    """
    token = _replay_enabled.set(False)
    try:
        yield
    finally:
        _replay_enabled.reset(token)


@contextmanager
def empty_reply_ends_turn(enabled: bool = True) -> Iterator[None]:
    """Treat an empty provider reply as final instead of replaying it."""
    token = _empty_reply_ends_turn.set(enabled)
    try:
        yield
    finally:
        _empty_reply_ends_turn.reset(token)


def empty_reply_is_final(error: EmptyStreamError) -> bool:
    """Whether the caller accepts this empty reply as the end of the turn."""
    return error.normal_finish and (_empty_reply_ends_turn.get() or error.empty_message)


def get_recovery_budget() -> RecoveryBudget | None:
    """Return the current generation's shared budget, if any."""
    return _budget.get()


def recovery_active() -> bool:
    """Whether adapter-local retries must be suppressed (one provider attempt)."""
    return get_recovery_budget() is not None


def _long_request_timeout() -> float | None:
    """The configured ``LLM_API_TIMEOUT`` if it exceeds the default allowance."""
    from ..config import get_config

    try:
        timeout = parse_api_timeout(get_config().get_env("LLM_API_TIMEOUT"), None)
    except ValueError:
        # Providers that use the setting reject it at startup.
        return None
    return timeout if timeout and timeout > DEFAULT_RECOVERY_SECONDS else None


@contextmanager
def recovery_scope() -> Iterator[RecoveryBudget]:
    """Share one allowance across reply retries and context-overflow fallbacks.

    This only establishes accounting; recover_generation still owns replay.
    Nested scopes reuse the same mutable budget without resetting its deadline.
    """
    existing = get_recovery_budget()
    if existing is not None:
        yield existing
        return
    attempts = get_max_retries()
    # Keep the existing offline-suite ceiling used by provider decorators. The
    # user-facing policy is still authoritative: this knob can only lower it.
    test_limit = os.environ.get("GPTME_TEST_MAX_RETRIES")
    if test_limit is not None:
        try:
            parsed = int(test_limit)
        except ValueError:
            logger.warning("Invalid GPTME_TEST_MAX_RETRIES value: %r", test_limit)
        else:
            if parsed >= 1:
                attempts = min(attempts, parsed)
    deadline = time.monotonic() + DEFAULT_RECOVERY_SECONDS
    request_timeout = None
    if (cap := _deadline_cap.get()) is not None:
        # An auxiliary reply must end within the enclosing request's deadline.
        deadline = min(deadline, cap)
    else:
        request_timeout = _long_request_timeout()
    budget = RecoveryBudget(attempts, deadline, request_timeout=request_timeout)
    token = _budget.set(budget)
    try:
        yield budget
    finally:
        _budget.reset(token)


@contextmanager
def independent_recovery_scope(*, inherit_deadline: bool = True) -> Iterator[None]:
    """Give an auxiliary reply its own allowance instead of the enclosing one.

    A GENERATION_PRE hook that makes its own LLM call (the context selector)
    runs inside the main request's ``recovery_scope``. Without this, its send
    counts as one of the main request's attempts, so with
    ``GPTME_LLM_MAX_RETRIES=1`` the main request is never sent. The generation
    gate (Stop) still applies, and the enclosing request's deadline caps the
    auxiliary reply's own deadline. Its retries are not reported to the bound
    consumer, which would show them as failures of the main reply. SDK network phase timeouts use the remaining
    allowance, but the selector can still consume all of that allowance.

    Set ``inherit_deadline=False`` for a separately submitted request, such as
    /btw during a long stream, that can outlive the enclosing reply's deadline.
    """
    enclosing = get_recovery_budget()
    cap = enclosing.deadline if enclosing is not None else _deadline_cap.get()
    cap_token = _deadline_cap.set(cap if inherit_deadline else None)
    budget_token = _budget.set(None)
    recovering_token = _recovering.set(False)
    notification_token = _notification.set(None)
    try:
        yield
    finally:
        _notification.reset(notification_token)
        _recovering.reset(recovering_token)
        _deadline_cap.reset(cap_token)
        _budget.reset(budget_token)


def recovery_remaining_seconds() -> float | None:
    """Allowance for adapters to cap one request's network timeout.

    This is what is left until the deadline, or a longer ``LLM_API_TIMEOUT``.
    ``reserve_recovery_request`` still refuses a send after the deadline.
    """
    budget = get_recovery_budget()
    if budget is None:
        return None
    return max(0.0, budget.deadline - time.monotonic(), budget.request_timeout or 0.0)


def recovery_request_available() -> bool:
    """Whether ``reserve_recovery_request`` would admit one more send."""
    budget = get_recovery_budget()
    if budget is None:
        return True
    return time.monotonic() < budget.deadline and budget.requests < budget.max_attempts


def reserve_recovery_request() -> None:
    """Debit immediately before an actual provider send (including fallbacks).

    Outside reply recovery this is a no-op. Adapter local retry suppression is
    still needed; this guard additionally counts capability/degeneration resends.
    """
    budget = get_recovery_budget()
    if budget is None:
        return
    if time.monotonic() >= budget.deadline:
        raise _budget_error("LLM recovery deadline exceeded")
    if budget.requests >= budget.max_attempts:
        raise _budget_error("LLM recovery provider request budget exhausted")
    budget.requests += 1


@contextmanager
def recovery_notifications(
    callback: Callable[[RetryNotice], None], *, adapter_retries: bool = False
) -> Iterator[None]:
    """Bind an attempt-reset consumer for this context (TUI/server/ACP).

    Called before waiting/replaying, including nonstreaming retries. Callback
    exceptions propagate, never retry. The binding is restored on every exit.
    A default stderr warning still announces discarding partial output.

    ``adapter_retries`` also reports the adapters' own retry loops. Those run
    for requests outside ``recover_generation``, so only a caller that sends its
    main request that way (the server) wants it: elsewhere they belong to a hook
    or tool, and would look like a failure of the reply.
    """
    token = _notification.set(callback)
    adapter_token = _adapter_retries.set(adapter_retries)
    try:
        yield
    finally:
        _adapter_retries.reset(adapter_token)
        _notification.reset(token)


def notify_retry(
    attempt: int, max_attempts: int, error: Exception, delay: float
) -> None:
    """Tell the bound consumer that an adapter's own retry loop will try again.

    Adapter loops only retry before any output, so nothing is discarded.
    """
    if _adapter_retries.get() and (callback := _notification.get()):
        from .sent_keys import attach_sent_keys

        attach_sent_keys(error)
        callback(RetryNotice(attempt, max_attempts, error, delay, False))


def _transient_openai_stream_error(error: BaseException) -> bool:
    """Classify plain APIError from HTTP-200 SSE, not an HTTP status error.

    Explicit codes/types override diagnostic text, so a permanent or unknown
    error never becomes retryable merely by mentioning an overload/timeout.
    Without a code, retain the adapter's supported transient message hints.
    """
    body = getattr(error, "body", None)
    payloads = [body] if isinstance(body, dict) else []
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        payloads.append(body["error"])
    codes = [
        str(payload[key]).lower()
        for payload in payloads
        for key in ("code", "type")
        if payload.get(key) is not None
    ]
    if codes:
        return all(
            (code in _TRANSIENT_STREAM_CODES)
            or (
                code.isdecimal()
                and (int(code) in (408, 409, 429) or 500 <= int(code) < 600)
            )
            for code in codes
        )
    # The host's own sentence is appended to ``message`` (restore_provider_reason):
    # its words must not decide whether a request is sent again.
    texts = [] if _openrouter_upstream_reason(body) else [getattr(error, "message", "")]
    if isinstance(body, str):
        texts.append(body)
    for payload in payloads:
        texts.extend(
            payload.get(key, "")
            for key in ("error", "message")
            if isinstance(payload.get(key, ""), str)
        )
    combined = " ".join(str(text) for text in texts).lower()
    return any(
        hint in combined
        for hint in ("overload", "internal", "timeout", "rate limit", "server_error")
    )


# Request-construction failures: replaying the identical request cannot succeed.
# Matched by class name + module root so it covers httpx, httpx2 (Anthropic) and h11.
_DETERMINISTIC_REQUEST_ERRORS = frozenset({"UnsupportedProtocol", "InvalidURL"})
# h11 raises LocalProtocolError for request-construction failures (an API key with
# a trailing newline) *and* for connection-state violations such as "Can't send
# data when our state is ERROR" on a reused keep-alive connection, which a fresh
# attempt can recover from. Only the header-validation form is deterministic.
_DETERMINISTIC_LOCAL_PROTOCOL_HINTS = ("illegal header name", "illegal header value")
_TRANSPORT_MODULE_ROOTS = frozenset({"httpx", "httpx2", "h11"})


# Ollama's words when a model doesn't fit into memory, sent as a 500. Older versions
# say "llama runner", newer ones "llama-server"; "signal: killed" is Linux ending the
# process that took the last of the memory.
_OUT_OF_MEMORY_RE = re.compile(
    r"llama[ -](?:runner|server) (?:process |reported ).*"
    r"(?:signal: killed|out[ -]?of[ -]?(?:device[ -]?)?memory"
    r"|(?:not enough|insufficient) memory|(?:unable|failed) to allocate"
    r"|allocation failed|malloc failed|failed to reserve graph)"
    r"|model requires more system memory",
    re.IGNORECASE | re.DOTALL,
)


def is_out_of_memory_error(error: BaseException) -> bool:
    """True if the user's own model server could not fit the model into memory."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        inner = body["error"] if isinstance(body.get("error"), dict) else body
        metadata = inner.get("metadata")
        # OpenRouter names the remote host here, also through a proxy or
        # gptme.ai. That host's memory is not the user's, and a retry can help.
        if isinstance(metadata, dict) and metadata.get("provider_name"):
            return False
    return getattr(error, "status_code", None) == 500 and bool(
        # The text can be just the code, the reason in the body is cut when long.
        _OUT_OF_MEMORY_RE.search(f"{error} {_reason_in_body(body)}")
    )


def is_deterministic_request_error(error: BaseException) -> bool:
    """True if *error* or a cause is a failure that every retry would repeat: a
    malformed URL or header (bad scheme, bad base URL, API key containing a
    newline), a certificate that does not verify, a proxy that wants a login, or
    a model that doesn't fit into the memory of the user's own server."""
    if is_out_of_memory_error(error):
        return True
    seen: set[int] = set()
    err: BaseException | None = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        for cls in type(err).__mro__:
            if (cls.__module__ or "").split(".", 1)[0] not in _TRANSPORT_MODULE_ROOTS:
                continue
            if cls.__name__ in _DETERMINISTIC_REQUEST_ERRORS:
                return True
            if cls.__name__ == "ConnectError" and "CERTIFICATE_VERIFY_FAILED" in str(
                err
            ):
                return True
            if cls.__name__ == "ConnectError" and _at_default_local_address(error):
                # A missing setting, or Ollama isn't started: say so at once.
                return True
            if cls.__name__ == "ProxyError" and str(err).startswith("407"):
                return True
            if cls.__name__ == "LocalProtocolError" and any(
                hint in str(err).lower() for hint in _DETERMINISTIC_LOCAL_PROTOCOL_HINTS
            ):
                return True
        err = err.__cause__ or err.__context__
    return False


def _at_default_local_address(error: BaseException) -> bool:
    """True if a request went to Ollama's address only because none was set."""
    from ..config import get_config
    from .provider_plugins import discover_provider_plugins

    try:
        url = str(error.request.url)  # type: ignore[attr-defined]
    except (AttributeError, RuntimeError):  # httpx raises when it has no request
        return False
    if not url.startswith(OLLAMA_DEFAULT_BASE_URL):
        return False
    config = get_config()
    named = [p.base_url for p in config.user.providers]
    named += [p.base_url for p in discover_provider_plugins()]
    return not (
        config.get_env("OPENAI_API_BASE")
        or config.get_env("OPENAI_BASE_URL")
        or any((u or "").startswith(OLLAMA_DEFAULT_BASE_URL) for u in named)
    )


def _netloc(host: str, port: int | None) -> str:
    netloc = f"[{host}]" if ":" in host else host
    return f"{netloc}:{port}" if port is not None else netloc


def _environment_proxy(scheme: str, host: str) -> str | None:
    """The proxy the HTTP client takes from the environment, without credentials."""
    proxies = getproxies()
    proxy = proxies.get(scheme) or proxies.get("all")
    if not proxy or proxy_bypass(host):
        return None
    try:
        parts = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
        if not parts.hostname:
            return None
        return f"{parts.scheme}://{_netloc(parts.hostname, parts.port)}"
    except ValueError:  # e.g. a port that is not a number
        return None


def _connection_hint(reason: str, host: str, proxy: str | None) -> str:
    """What to do next about a failed connection, if the reason tells."""
    if reason.startswith("407"):
        return (
            "The proxy wants a login: put it in the proxy URL, "
            "as in http://user:password@host:port"
        )
    if "CERTIFICATE_VERIFY_FAILED" in reason:
        if "not yet valid" in reason or "has expired" in reason:
            return "Check that this computer's date and time are right"
        # OpenSSL 1.1 and LibreSSL write "self signed", OpenSSL 3 "self-signed".
        if "self signed" in reason.replace("-", " ") or "local issuer" in reason:
            return (
                "If you trust this server or your network inspects HTTPS, "
                "point SSL_CERT_FILE at its CA certificate"
            )
        return ""
    if not proxy and host in ("localhost", "127.0.0.1", "::1"):
        return "Is the local server running?"
    return ""


def describe_connection_failure(error: BaseException) -> str | None:
    """Say which server could not be reached and why, or None for other errors.

    The SDKs report every failed connection as a bare "Connection error." and
    keep the reason in the cause chain. Only scheme, host and port of the URL
    are named: the rest can carry credentials. Behind a proxy it is the proxy
    that may be down, so that is named too.
    """
    if not any(c.__name__ == "APIConnectionError" for c in type(error).__mro__):
        return None
    seen: set[int] = set()
    err: BaseException | None = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if any(
            c.__name__ in ("ConnectError", "ProxyError")
            and (c.__module__ or "").split(".", 1)[0] in _TRANSPORT_MODULE_ROOTS
            for c in type(err).__mro__
        ):
            break
        err = err.__cause__ or err.__context__
    else:
        return None
    url = getattr(getattr(error, "request", None), "url", None)
    if url is None or not url.host:
        return None
    host = str(url.host)
    proxy = _environment_proxy(url.scheme, host)
    reason = re.sub(r"^\[Errno -?\d+\] ", "", str(err)).strip()
    text = f"Could not connect to {url.scheme}://{_netloc(host, url.port)}"
    if proxy:
        text += f" through the proxy {proxy}"
    if reason:
        text += f" ({reason})"
    if not proxy and _at_default_local_address(error):
        text += (
            ". Is Ollama running? For another server, set OPENAI_BASE_URL to its "
            "address, as in http://127.0.0.1:1234/v1"
        )
    elif hint := _connection_hint(reason, host, proxy):
        text += f". {hint}"
    return text


def _reason_in_body(body: object, *, _depth: int = 0) -> str | None:
    """The provider's sentence in an error body, whatever shape it comes in.

    OpenAI's ``{"message": ...}``, a list of those (Gemini), a plain string
    (LM Studio), ``{"detail": ...}`` (FastAPI). HTML pages are no reason.
    """
    # Error formatting must not replace the original failure with a stack overflow.
    if _depth >= 20:
        return None
    if isinstance(body, str):
        # Escape sequences and other control characters must not reach the terminal.
        text = " ".join("".join(c if c.isprintable() else " " for c in body).split())
        if not text or text.startswith("<"):
            return None
        return text if len(text) <= 400 else text[:399] + "…"
    if isinstance(body, dict):
        values = [body.get(key) for key in ("message", "error", "detail", "msg")]
    elif isinstance(body, list):
        values = body
    else:
        return None
    return next(
        (
            reason
            for value in values
            if (reason := _reason_in_body(value, _depth=_depth + 1))
        ),
        None,
    )


def _openrouter_upstream_reason(body: object) -> str | None:
    """What the host behind OpenRouter said, e.g. ``Amazon Bedrock: <reason>``.

    OpenRouter's own message is often just "Provider returned error"; the host
    and its answer (text or JSON) are in ``metadata``.
    """
    if not isinstance(body, dict):
        return None
    if isinstance(body.get("error"), dict):
        body = body["error"]
    metadata = body.get("metadata")
    if not isinstance(metadata, dict):
        return None
    raw = metadata.get("raw")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            reason = _reason_in_body(parsed)
            # JSON without a sentence in it is still better than nothing, but
            # not when the sentence was left out for being an HTML page.
            if reason or isinstance(parsed, str) or "<html" in raw.lower():
                raw = reason
        except (ValueError, RecursionError):
            pass
    reason = _reason_in_body(raw)
    if not reason:
        return None
    # Same cleanup and cut as the reason: the host chooses this text too.
    name = _reason_in_body(metadata.get("provider_name"))
    return f"{name}: {reason}" if name else reason


def restore_provider_reason(error: BaseException) -> None:
    """Put the provider's reason back into an error that says too little.

    openai 3 builds the text from ``error.message`` alone, so every other body
    shape leaves a bare "Error code: 400" for the user, and an error from a host
    behind OpenRouter a bare "Provider returned error".
    """
    text = str(error)
    body = getattr(error, "body", None)
    status = getattr(error, "status_code", None)
    if status is not None and text == f"Error code: {status}":
        if reason := _reason_in_body(body):
            text += f" - {reason}"
    upstream = _openrouter_upstream_reason(body)
    if upstream:
        from .credential_errors import PROVIDER_ATTR, without_sent_key

        # Redact first: the sentence already in the text is the redacted one.
        upstream = without_sent_key(
            upstream, getattr(error, PROVIDER_ATTR, "openrouter"), error
        )
        if upstream not in text and str(body) not in text:
            text += f" ({upstream})"
    if text == str(error):
        return
    error.args = (text, *error.args[1:])
    if hasattr(error, "message"):
        error.message = text


def describe_failed_attempt(error: BaseException) -> str | None:
    """Why the provider could not be reached or refused, or None if unknown.

    Without the API key: some servers repeat it in their error text.
    """
    from .credential_errors import PROVIDER_ATTR, without_sent_key

    if reason := describe_connection_failure(error):
        return reason
    status = getattr(error, "status_code", None)
    if status is None:  # requests, e.g. openai-subscription
        status = getattr(getattr(error, "response", None), "status_code", None)
        return f"Error code: {status}" if status else None
    reason = _reason_in_body(getattr(error, "body", None))
    if not (status and reason):
        return None
    reason = without_sent_key(reason, getattr(error, PROVIDER_ATTR, ""), error)
    return f"Error code: {status} - {reason}"


def is_lost_connection(error: BaseException) -> bool:
    """Whether the connection was cut or timed out, by the type of the error.

    Also true for an error the provider reported itself if its class derives
    from a protocol error (``ResponsesStreamError``): check for those first.
    """
    import requests

    if isinstance(
        error,
        (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ),
    ):
        return True
    if isinstance(
        error, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
    ):
        return True
    # Anthropic can use httpx2. Keep it optional and avoid loading SDKs at startup.
    modules = {(c.__module__ or "").split(".", 1)[0] for c in type(error).__mro__}
    if "httpx2" in modules:
        import httpx2

        if isinstance(
            error,
            (httpx2.TimeoutException, httpx2.NetworkError, httpx2.RemoteProtocolError),
        ):
            return True
    return bool(modules & {"openai", "anthropic"}) and any(
        c.__name__ in {"APIConnectionError", "APITimeoutError"}
        for c in type(error).__mro__
    )


def stream_tail_lost(error: BaseException) -> bool:
    """Whether only the connection failed, while reading past a finished reply.

    Not when the provider reported a failure of the generation, and not when a
    Stop or a cancel may have cut the connection itself.
    """
    from .openai_responses import ResponsesStreamError

    return (
        is_lost_connection(error)
        and not isinstance(error, (ResponsesStreamError, EmptyStreamError))
        and not retry_wait_aborted()
    )


def is_transient_provider_error(error: BaseException) -> bool:
    """Allowlist actual tagged transport/status failures, not arbitrary SDK errors."""
    if not getattr(error, "_gptme_from_llm_reply", False):
        return False
    if getattr(error, "_gptme_generation_chunk_hook_emitted", False):
        return False
    if is_deterministic_request_error(error):
        return False
    # Not at module level: gptme.chat loads this module for EmptyStreamError.
    import requests

    # These are HTTP-200 application errors disguised as RemoteProtocolError.
    # Only explicitly transient codes are replayable, never unknown/permanent ones.
    from .openai_responses import ResponsesStreamError

    if isinstance(error, ResponsesStreamError):
        return error.code in _TRANSIENT_STREAM_CODES
    if isinstance(error, EmptyStreamError) and not error.normal_finish:
        # Malformed native finish, Responses `incomplete`, or billed-but-unreceived
        # output: replaying the same request re-bills and repeats the cut-off.
        # (native_finish_reason: gemini-4-neon 11/11 identical attempts)
        return False
    if isinstance(error, EmptyStreamError) and empty_reply_is_final(error):
        # The caller accepts an empty reply as the model ending its turn (e.g.
        # gpt-6.1-sol after its last tool result, with no `complete` tool):
        # replaying it repeats the same empty answer up to the attempt limit.
        # So does replaying a message that arrived and is empty, for any caller.
        return False
    if is_lost_connection(error):
        return True
    modules = {(c.__module__ or "").split(".", 1)[0] for c in type(error).__mro__}
    sdk = bool(modules & {"openai", "anthropic"})
    status_error = isinstance(error, (requests.HTTPError, httpx.HTTPStatusError)) or sdk
    if "httpx2" in modules:
        import httpx2

        status_error = status_error or isinstance(error, httpx2.HTTPStatusError)
    if not status_error:
        return False
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if status == 429 and is_quota_exhausted(error):
        return False
    if status == 200 and "anthropic" in modules:
        # The Anthropic SDK raises a mid-stream SSE ``error`` event as an
        # APIStatusError carrying the HTTP 200 of the stream; classify its type.
        body = getattr(error, "body", None)
        inner = body.get("error") if isinstance(body, dict) else None
        kind = inner.get("type") if isinstance(inner, dict) else None
        return isinstance(kind, str) and kind.lower() in _ANTHROPIC_SSE_TRANSIENT_TYPES
    if status is not None:
        # 409 matches the legacy provider retry decorators (llm_openai/llm_anthropic).
        return isinstance(status, int) and (
            status in (408, 409, 429) or 500 <= status < 600
        )
    if "openai" in modules:
        from openai import APIError

        if isinstance(error, APIError):
            return _transient_openai_stream_error(error)
    return False


def recover_generation(generate: Callable[[], T]) -> T:
    """Replay a complete uncommitted generation on narrowly allowed failures.

    Nested reply calls share the outer scope and do not create a second loop.
    No Message is returned on exhaustion, deadline, cancellation, or permanent
    failure. The original last exception is raised for interactive resumption.
    """
    if _recovering.get():
        return generate()
    from .sent_keys import capture_sent_keys

    with capture_sent_keys(), recovery_scope() as budget:
        return _recover_with_budget(generate, budget)


def _recover_with_budget(generate: Callable[[], T], budget: RecoveryBudget) -> T:
    from .partial_reply import pass_on_partial_reply
    from .request_cancel import RequestAborted, request_aborted
    from .request_limits import bounded_attempts, request_budget_exhausted
    from .sent_keys import attach_sent_keys

    # Stop at the strict send ceiling without replacing the last provider error
    # with a later reserve_request ValueError (or sleeping after the last send).
    attempt_limit = bounded_attempts(budget.max_attempts)
    token = _recovering.set(True)
    generation = current_generation()
    try:
        while True:
            # A Stop must also gate retries: the gate is checked once in reply()
            # before the first attempt, but a cancel can land during the backoff
            # wait. No provider request may start after it.
            check_generation_gate()
            if time.monotonic() >= budget.deadline:
                raise _budget_error("LLM recovery deadline exceeded")
            if (
                budget.attempts >= attempt_limit
                or budget.requests >= budget.max_attempts
                or request_budget_exhausted()
            ):
                raise _budget_error("LLM recovery provider request budget exhausted")
            budget.attempts += 1
            try:
                return generate()
            except Exception as error:
                if request_aborted():
                    # The cancel itself may have cut the connection.
                    raise RequestAborted(
                        "Subagent cancelled during provider request"
                    ) from error
                if (
                    not _replay_enabled.get()
                    or not is_transient_provider_error(error)
                    or budget.attempts >= attempt_limit
                    or budget.requests >= budget.max_attempts
                    or request_budget_exhausted()
                ):
                    raise
                # The shared policy may cap Retry-After for legacy adapter callers.
                # Never replay sooner than a provider's raw Retry-After here.
                delay = max(
                    retry_delay_for_error(error, budget.attempts - 1),
                    _retry_after_seconds(error) or 0.0,
                )
                remaining = budget.deadline - time.monotonic()
                try:
                    subagent_remaining = remaining_subagent_timeout()
                except TimeoutError:
                    raise error from None
                if (
                    not math.isfinite(delay)
                    or delay >= remaining
                    or (subagent_remaining is not None and delay >= subagent_remaining)
                ):
                    raise
                attach_sent_keys(error)
                notice = RetryNotice(
                    budget.attempts,
                    budget.max_attempts,
                    error,
                    delay,
                    bool(getattr(error, "_gptme_llm_reply_output_emitted", False)),
                )
                reason = describe_failed_attempt(error)
                logger.warning(
                    "Discarding %sLLM attempt %d/%d after %s; retrying in %.1fs%s",
                    "partial " if notice.partial_output else "failed ",
                    notice.attempt,
                    notice.max_attempts,
                    type(error).__name__,
                    delay,
                    f". {reason}" if reason else "",
                )
                try:
                    callback = _notification.get()
                    if callback is not None:
                        callback(notice)
                    # Consumer reset can itself take time; never begin a wait or a
                    # provider attempt after the monotonic budget has expired.
                    if delay >= budget.deadline - time.monotonic():
                        raise
                    # The third argument (abort predicate) makes the wait end as
                    # soon as Stop or a subagent cancel arrives instead of
                    # sleeping out the delay.
                    if (
                        backoff_wait(delay, generation, retry_wait_aborted)
                        or time.monotonic() >= budget.deadline
                    ):
                        # If the wait ended because of Stop, surface that signal
                        # instead of the provider error so the caller cancels.
                        check_generation_gate()
                        if request_aborted():
                            raise RequestAborted(
                                "Subagent cancelled during provider retry"
                            ) from error
                        raise
                except KeyboardInterrupt as interrupt:
                    # No newer attempt began, so the broken-off text is still
                    # the last thing the reader saw: keep it with the stop.
                    pass_on_partial_reply(error, interrupt)
                    raise
    finally:
        _recovering.reset(token)
