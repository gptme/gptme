"""Exercise real initialized SDKs and OTLP serialization without network traffic."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("error_content", "model_content", "context_content"),
    [
        (None, "false", False),
        ("false", "false", False),
        ("", "true", False),
        ("false", "false", True),
        ("yes", "false", False),
        ("true", "false", False),
        ("TrUe", "false", False),
    ],
)
def test_initialized_error_export_privacy(
    error_content: str | None, model_content: str, context_content: bool
) -> None:
    for dependency in (
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        "opentelemetry.instrumentation.openai",
        "opentelemetry.instrumentation.anthropic",
        "opentelemetry.instrumentation.flask",
        "opentelemetry.instrumentation.requests",
        "opentelemetry.instrumentation.threading",
        # The probe drives the real SDK clients through a mocked transport.
        "openai",
        "anthropic",
        "httpx",
    ):
        pytest.importorskip(dependency)
    env = dict(os.environ)
    env["TEST_ERROR_CONTENT"] = error_content or ""
    env["TEST_MODEL_CONTENT"] = model_content
    env["TEST_CONTEXT_CONTENT"] = str(context_content).lower()
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("telemetry_error_probe.py"))],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["coverage_complete"]
    assert report["network_attempts"] == 0
    assert not report["metric_secret_survives"]
    assert report["trace_secret_survives"] == ((error_content or "").lower() == "true")


def test_export_view_preserves_original_span_and_known_metadata() -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from opentelemetry.sdk.trace import Event, ReadableSpan
    from opentelemetry.trace import Status, StatusCode

    from gptme.util._telemetry_privacy import _without_error_content, error_type_label

    original = ReadableSpan(
        name="fixture",
        attributes={"function.error.message": "private note", "duration": 0.2},
        events=[
            Event(
                "exception",
                {
                    "exception.type": "openai.BadRequestError",
                    "exception.escaped": "False",
                    "exception.message": "private note",
                    "exception.stacktrace": "source with private note",
                    "vendor.body": "private note",
                },
            )
        ],
        status=Status(StatusCode.ERROR, "private note"),
        start_time=1,
        end_time=2,
    )
    sanitized = _without_error_content(original)
    assert sanitized is not original
    assert sanitized.attributes == {"duration": 0.2}
    assert sanitized.events[0].attributes == {
        "exception.type": "BadRequestError",
        "exception.escaped": "False",
    }
    assert sanitized.status.status_code == StatusCode.ERROR
    assert sanitized.status.description is None
    assert sanitized.start_time == 1 and sanitized.end_time == 2
    assert original.status.description == "private note"
    assert original.attributes is not None
    assert original.events[0].attributes is not None
    assert original.attributes["function.error.message"] == "private note"
    assert original.events[0].attributes["vendor.body"] == "private note"
    assert error_type_label("anthropic.BadRequestError") == "BadRequestError"
    assert error_type_label("private.ValueError") == "Error"
    assert error_type_label("private note") == "Error"


@pytest.mark.parametrize("marker", [True, False, "True", "False", "private note"])
def test_escaped_marker_keeps_safe_values_and_their_types(marker: bool | str) -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from gptme.util._telemetry_privacy import _error_attributes

    attributes = _error_attributes({"exception.escaped": marker})
    assert attributes is not None
    if marker == "private note":
        assert "exception.escaped" not in attributes
    else:
        assert attributes["exception.escaped"] == marker
        assert type(attributes["exception.escaped"]) is type(marker)


@pytest.mark.parametrize(
    "key", ["errorMessage", "Error.Message", "llm.HTTPError.body", "ExceptionText"]
)
def test_camel_case_and_capitalised_error_keys_are_withheld(key: str) -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from gptme.util._telemetry_privacy import _error_attributes

    attributes = _error_attributes({key: "private note", "terrorism.count": 1})
    assert attributes is not None
    assert key not in attributes
    # Word matching, not substring: unrelated keys still pass.
    assert attributes["terrorism.count"] == 1


def test_export_view_preserves_sdk_drop_counts_on_the_wire() -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.trace import SpanLimits, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from opentelemetry.trace import Link, SpanContext

    from gptme.util._telemetry_privacy import _without_error_content

    exporter = InMemorySpanExporter()
    provider = TracerProvider(
        span_limits=SpanLimits(
            max_attributes=2, max_events=1, max_links=1, max_event_attributes=3
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        with provider.get_tracer(__name__).start_as_current_span(
            "limited",
            links=[Link(SpanContext(1, 1, False)), Link(SpanContext(2, 2, False))],
        ) as span:
            span.set_attribute("discarded", 1)
            span.set_attribute("error.message", "private note")
            span.set_attribute("duration", 0.2)
            span.add_event("discarded")
            span.add_event(
                "exception",
                {
                    "discarded": 1,
                    "exception.type": "ValueError",
                    "exception.escaped": "False",
                    "vendor.body": "private note",
                },
            )
        original = exporter.get_finished_spans()[0]
        sanitized = _without_error_content(original)
        for view in (original, sanitized):
            wire = encode_spans([view]).resource_spans[0].scope_spans[0].spans[0]
            assert wire.dropped_attributes_count == 1
            assert wire.dropped_events_count == 1
            assert wire.dropped_links_count == 1
            assert wire.events[0].dropped_attributes_count == 1
        assert sanitized.attributes == {"duration": 0.2}
        assert sanitized.events[0].attributes == {
            "exception.type": "ValueError",
            "exception.escaped": "False",
        }
        assert original.attributes is not None
        assert original.events[0].attributes is not None
        assert original.attributes["error.message"] == "private note"
        assert original.events[0].attributes["vendor.body"] == "private note"
    finally:
        provider.shutdown()


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        # Any *type key under an error/exception word exports only the bounded
        # category label, never caller text (gptme/gptme#5841).
        ("error.subType", "RateLimitError", "RateLimitError"),
        ("error.subType", "private note", "Error"),
        ("Error.Type", "openai.APITimeoutError", "APITimeoutError"),
        ("Error.Type", "private.ValueError", "Error"),
        ("error.Escaped", True, True),
        ("error.Escaped", "False", "False"),
    ],
)
def test_error_type_and_escaped_keys_export_only_bounded_values(
    key: str, value: str | bool, expected: str | bool
) -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from gptme.util._telemetry_privacy import _error_attributes

    attributes = _error_attributes({key: value})
    assert attributes is not None
    assert attributes[key] == expected
    assert type(attributes[key]) is type(expected)


def test_escaped_key_drops_free_text() -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from gptme.util._telemetry_privacy import _error_attributes

    attributes = _error_attributes({"error.Escaped": "private note"})
    assert attributes is not None
    assert "error.Escaped" not in attributes
