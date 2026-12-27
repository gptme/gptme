"""Outbound error policy, imported only when telemetry is initialized."""

import os
import re
from collections.abc import Sequence
from typing import Any

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.util import BoundedList
from opentelemetry.trace import Status
from opentelemetry.util.types import Attributes

from .url_redaction import redact_url_attributes

# Error labels are caller-controlled. Keep a finite vocabulary, not arbitrary
# class names or a credential-pattern blacklist. Unknown types remain errors.
_ERROR_TYPES = frozenset(
    {
        "ValueError",
        "TypeError",
        "RuntimeError",
        "OSError",
        "IOError",
        "TimeoutError",
        "ConnectionError",
        "PermissionError",
        "FileNotFoundError",
        "KeyError",
        "IndexError",
        "AttributeError",
        "AssertionError",
        "NotImplementedError",
        "ImportError",
        "ModuleNotFoundError",
        "BadRequestError",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "ConflictError",
        "UnprocessableEntityError",
        "RateLimitError",
        "InternalServerError",
        "APIConnectionError",
        "APITimeoutError",
        "APIStatusError",
        "APIError",
        "CancelledError",
        "KeyboardInterrupt",
        "SystemExit",
        "Exception",
        "Error",
        "unknown",
    }
)


def error_type_label(value: str) -> str:
    """Return a bounded error classification, never a freeform label."""
    if value in _ERROR_TYPES:
        return value
    # SDK exception events use qualified names. Match only known SDK modules,
    # never arbitrary suffixes of caller-controlled strings.
    module, _, name = value.rpartition(".")
    if module in {"openai", "anthropic", "builtins"} and name in _ERROR_TYPES:
        return name
    return "Error"


# Word boundaries inside camelCase keys: errorMessage, HTTPError.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _key_parts(key: str) -> list[str]:
    """Split an attribute key into lowercase words on ., _, - and camelCase."""
    return re.split(r"[._\-]+", _CAMEL_BOUNDARY.sub(".", key).lower())


def _error_attributes(attributes: Attributes, dropped: int = 0) -> Attributes:
    result = {}
    for key, value in (attributes or {}).items():
        parts = _key_parts(key)
        if "error" in parts or "exception" in parts:
            if parts[-1] == "type" and isinstance(value, str):
                value = error_type_label(value)
            elif parts[-1] == "escaped" and (
                isinstance(value, bool) or value in ("True", "False")
            ):
                # Preserve the SDK's wire type; only validated bool markers
                # (not arbitrary caller-controlled text) may pass through.
                pass
            else:
                continue
        result[key] = value
    # Do not impose fresh limits or count deliberate privacy removals as SDK
    # overflow. OTLP reads drop counts from these bounded containers.
    filtered = BoundedAttributes(attributes=result)
    filtered.dropped = dropped
    return filtered


def _without_error_content(span: ReadableSpan) -> ReadableSpan:
    """Copy the export view; never mutate spans seen by other processors."""
    events = BoundedList.from_seq(
        None,
        [
            Event(
                event.name,
                # Exception events have an explicit safe schema. Do not forward
                # vendor-specific bodies merely because the key is unfamiliar.
                attributes=(
                    _error_attributes(
                        {
                            key: value
                            for key, value in (event.attributes or {}).items()
                            if key in {"exception.type", "exception.escaped"}
                        },
                        event.dropped_attributes,
                    )
                    if event.name == "exception"
                    else _error_attributes(event.attributes, event.dropped_attributes)
                ),
                timestamp=event.timestamp,
            )
            for event in span.events
        ],
    )
    events.dropped = span.dropped_events
    links = BoundedList.from_seq(None, span.links)
    links.dropped = span.dropped_links
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=_error_attributes(span.attributes, span.dropped_attributes),
        events=events,
        links=links,
        kind=span.kind,
        status=Status(span.status.status_code),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def _without_url_tokens(span: ReadableSpan) -> ReadableSpan:
    """Copy the export view with ``token=`` removed from URL attributes."""
    redacted = redact_url_attributes(span.attributes)
    if redacted is None:
        return span
    attributes = BoundedAttributes(attributes=redacted)
    attributes.dropped = span.dropped_attributes
    events = BoundedList.from_seq(None, span.events)
    events.dropped = span.dropped_events
    links = BoundedList.from_seq(None, span.links)
    links.dropped = span.dropped_links
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=events,
        links=links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class ErrorSafeOTLPSpanExporter(OTLPSpanExporter):
    """Apply error policy immediately before OTLP encoding and transport."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Capture policy at initialization, not in the batch worker's context.
        self._include_error_content = (
            os.getenv("GPTME_TELEMETRY_ERROR_CONTENT", "").lower() == "true"
        )

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not self._include_error_content:
            spans = tuple(_without_error_content(span) for span in spans)
        # The server token must never leave the process, whatever the error policy.
        return super().export(tuple(_without_url_tokens(span) for span in spans))
