"""Outbound error policy, imported only when telemetry is initialized."""

import os
from collections.abc import Sequence
from typing import Any

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import Status
from opentelemetry.util.types import Attributes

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


def _error_attributes(attributes: Attributes) -> Attributes:
    result = {}
    for key, value in (attributes or {}).items():
        parts = key.replace("_", ".").split(".")
        if "error" in parts or "exception" in parts:
            if parts[-1] == "type" and isinstance(value, str):
                value = error_type_label(value)
            elif parts[-1] == "escaped" and (
                isinstance(value, bool) or value in ("True", "False")
            ):
                value = value is True or value == "True"
            else:
                continue
        result[key] = value
    return result


def _without_error_content(span: ReadableSpan) -> ReadableSpan:
    """Copy the export view; never mutate spans seen by other processors."""
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=_error_attributes(span.attributes),
        events=[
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
                        }
                    )
                    if event.name == "exception"
                    else _error_attributes(event.attributes)
                ),
                timestamp=event.timestamp,
            )
            for event in span.events
        ],
        links=span.links,
        kind=span.kind,
        status=Status(span.status.status_code),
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
        return super().export(spans)
