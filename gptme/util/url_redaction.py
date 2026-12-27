"""Keep the server token and preview tickets out of request logs and telemetry.

``require_auth`` still accepts the token as a ``?token=`` query parameter (SSE
from a cross-origin UI). Request URLs reach the werkzeug access log and, with
Flask instrumentation, ``http.target``/``http.url`` span attributes. The
instrumentation re-sets those after any request hook, so spans are redacted at
export instead (:class:`~gptme.util._telemetry_privacy.ErrorSafeOTLPSpanExporter`).

A preview ticket is part of the path, and of the query when a page is told where to
connect. It is found by its prefix, so it does not matter where it stands.
"""

import logging
import re
from typing import Any
from urllib.parse import unquote_plus

# The key of a ``?key=value`` pair (``url.query`` starts without the ``?``). It is
# compared after percent-decoding because the server decodes it too (``%74oken`` is
# the ``token`` parameter). A key stops at the next ``?``, so a long row of them is
# scanned once and not once for each.
_QUERY_KEY = re.compile(r"(?:^|[?&;])([^=?&;#\s\"']*)=")
# A value ends where the server ends it. A token may hold ``;`` or quotes: the
# access log decodes the address before it is written.
_QUERY_VALUE = re.compile(r"[^&#\s]*")
REDACTED = "REDACTED"

PREVIEW_TICKET_PREFIX = "gptme-pvt-"
_PREVIEW_TICKET = re.compile(re.escape(PREVIEW_TICKET_PREFIX) + r"[A-Za-z0-9_-]+")

# Span attributes that can carry the request URL or a part of it.
_URL_ATTRIBUTES = ("http.target", "http.url", "url.path", "url.query", "url.full")


def redact_preview_tickets(text: str) -> str:
    """Replace the preview tickets in ``text``."""
    return _PREVIEW_TICKET.sub(PREVIEW_TICKET_PREFIX + REDACTED, text)


def redact_url_token(text: str) -> str:
    """Replace preview tickets and the value of any ``token=`` parameter in ``text``."""

    text = redact_preview_tickets(text)

    parts: list[str] = []
    pos = 0
    for match in _QUERY_KEY.finditer(text):
        if match.start() < pos or unquote_plus(match[1]).lower() != "token":
            continue
        parts += [text[pos : match.end()], REDACTED]
        value = _QUERY_VALUE.match(text, match.end())
        pos = value.end() if value else match.end()
    return "".join(parts) + text[pos:]


def _redact_arg(arg: Any) -> Any:
    return redact_url_token(arg) if isinstance(arg, str) else arg


class QueryTokenFilter(logging.Filter):
    """Redact ``token=`` values from the message and arguments of a record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_url_token(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(_redact_arg(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: _redact_arg(v) for k, v in record.args.items()}
        return True


def install_werkzeug_token_redaction(app_logger: logging.Logger | None = None) -> None:
    """Attach :class:`QueryTokenFilter` to the werkzeug access logger (idempotent).

    Flask writes the path of a request that failed to ``app_logger``.
    """
    for log in (logging.getLogger("werkzeug"), app_logger):
        if log and not any(isinstance(f, QueryTokenFilter) for f in log.filters):
            log.addFilter(QueryTokenFilter())


def redact_url_attributes(attributes: Any) -> dict[str, Any] | None:
    """Return a copy of span ``attributes`` with tokens removed from URL values.

    None when nothing needed redacting, so callers can keep the original span.
    """
    changed: dict[str, Any] = {}
    for key in _URL_ATTRIBUTES:
        value = (attributes or {}).get(key)
        if isinstance(value, str) and (redacted := redact_url_token(value)) != value:
            changed[key] = redacted
    return {**attributes, **changed} if changed else None
