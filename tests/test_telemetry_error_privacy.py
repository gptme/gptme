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
        "exception.escaped": False,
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
