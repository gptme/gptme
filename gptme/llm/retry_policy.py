"""Shared retry policy for LLM provider calls.

gptme owns the retry/backoff policy for LLM requests. The provider SDKs
(openai, anthropic) also retry internally by default, which multiplies with
gptme's own retry loop: a single 429 turned into ``sdk_retries * max_retries``
requests, all inside a backoff window too short to outlast a rate-limit blip
(see https://github.com/gptme/gptme/issues/3668).

So: SDK-level retries are disabled (``SDK_MAX_RETRIES = 0``) for every client
constructed through ``llm_openai`` / ``llm_anthropic`` (including OpenAI-compatible
providers and grok-subscription). ``openai-subscription`` talks to ChatGPT's
backend with ``requests`` and has its own stream-retry loop — it does not use
an OpenAI SDK client. This module is the single place that decides how many
attempts gptme makes and how long it waits between them.

The default budget is ~5 minutes of cumulative backoff (1, 2, 4, 8, 16, 32,
then 60s per attempt), so a short upstream outage does not kill a long
autonomous session. Override with ``GPTME_LLM_MAX_RETRIES``.
"""

import json
import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

logger = logging.getLogger(__name__)

# Provider SDKs must not retry — gptme's retry decorators own the policy.
SDK_MAX_RETRIES = 0

# Attempts (including the first, non-retry attempt) made by gptme's decorators.
# 11 attempts with the delays below is ~303s (~5 min) of cumulative backoff.
DEFAULT_MAX_RETRIES = 11

# Exponential backoff: base_delay * 2**attempt, capped at MAX_RETRY_DELAY.
DEFAULT_BASE_DELAY = 1.0
MAX_RETRY_DELAY = 60.0


# Permanent quota errors: retrying cannot succeed before the quota resets
# (hours away for a plan cap). ``insufficient_quota`` is the OpenAI API billing
# error; ``usage_limit_reached`` is the ChatGPT-plan cap from the Codex backend.
_QUOTA_EXHAUSTED_CODES = frozenset({"insufficient_quota", "usage_limit_reached"})


def _error_body(error: BaseException) -> Any:
    """The provider's JSON error body: SDK ``.body``, else a requests response."""
    body = getattr(error, "body", None)
    if body is not None:
        return body
    # openai-subscription raises requests.HTTPError carrying the raw response.
    try:
        # httpx raises ResponseNotRead on an unread streamed body.
        text = getattr(getattr(error, "response", None), "text", None)
    except Exception:
        return None
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def is_quota_exhausted(error: BaseException) -> bool:
    """Check the provider error body for a permanent quota error."""
    body = _error_body(error)
    if not isinstance(body, dict):
        return False
    return any(
        isinstance(value := payload.get(key), str) and value in _QUOTA_EXHAUSTED_CODES
        for payload in (body, body.get("error"))
        if isinstance(payload, dict)
        for key in ("code", "type")
    )


_attempt_limit: ContextVar[int | None] = ContextVar("attempt_limit", default=None)


@contextmanager
def limit_attempts(attempts: int) -> Iterator[None]:
    """Make at most *attempts* per LLM call, for a caller who waits for an answer."""
    token = _attempt_limit.set(attempts)
    try:
        yield
    finally:
        _attempt_limit.reset(token)


def get_max_retries(default: int = DEFAULT_MAX_RETRIES) -> int:
    """Number of attempts for LLM calls, overridable via GPTME_LLM_MAX_RETRIES."""
    attempts = _configured_max_retries(default)
    limit = _attempt_limit.get()
    return attempts if limit is None else min(attempts, limit)


def _configured_max_retries(default: int) -> int:
    from ..config import get_config  # fmt: skip

    raw = get_config().get_env("GPTME_LLM_MAX_RETRIES")
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Invalid GPTME_LLM_MAX_RETRIES value: %r. Must be an integer, using %d.",
            raw,
            default,
        )
        return default
    if value < 1:
        logger.warning(
            "GPTME_LLM_MAX_RETRIES must be >= 1, got %d, using %d.", value, default
        )
        return default
    return value


def retry_delay(attempt: int, base_delay: float = DEFAULT_BASE_DELAY) -> float:
    """Capped exponential backoff delay for a zero-indexed attempt."""
    if base_delay == 0:
        return 0.0
    try:
        delay = math.ldexp(base_delay, attempt)
    except OverflowError:
        return MAX_RETRY_DELAY
    return min(delay, MAX_RETRY_DELAY)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _retry_after_seconds(error: Any) -> float | None:
    """Parse a provider response's Retry-After header, if present and valid."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("Retry-After")
    if not value:
        return None
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        delay = (retry_at - _utcnow()).total_seconds()
    return delay if delay >= 0 else None


def outlasts_retries(error: Any, retries_left: int) -> bool:
    """True if the provider's Retry-After lies beyond all the retries left, so
    none of them can succeed (a daily limit that resets in hours)."""
    retry_after = _retry_after_seconds(error)
    return retry_after is not None and retry_after > MAX_RETRY_DELAY * retries_left


def retry_delay_for_error(
    error: Any, attempt: int, base_delay: float = DEFAULT_BASE_DELAY
) -> float:
    """Return exponential backoff extended by Retry-After, within the delay cap."""
    exponential = retry_delay(attempt, base_delay)
    retry_after = _retry_after_seconds(error)
    if retry_after is None:
        return exponential
    return min(max(exponential, retry_after), MAX_RETRY_DELAY)
