"""Fail if synthetic secrets survive actual initialized OTLP error export.

Run in a fresh subprocess with the telemetry dependencies installed. Optional
--source /absolute/gptme-checkout tests a repair checkout with existing dependencies.
Real gptme initialization, span/metric processors, and HTTP OTLP serialization run.
Only HTTP transport is intercepted; no live collector or provider is contacted.
Outputs contain field paths/booleans, never telemetry bodies or error messages.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch
from urllib.parse import urlparse


def run(source: Path | None) -> dict:
    if source:
        if not source.is_absolute() or not (source / "gptme").is_dir():
            raise ValueError("source must name an absolute gptme checkout")
        sys.path.insert(0, str(source))
    error_content = os.environ.get("TEST_ERROR_CONTENT", "")
    model_content = os.environ.get("TEST_MODEL_CONTENT", "false")
    context_content = os.environ.get("TEST_CONTEXT_CONTENT", "false") == "true"
    os.environ.clear()
    os.environ["GPTME_TELEMETRY_ERROR_CONTENT"] = error_content
    os.environ.update(
        GPTME_TELEMETRY_ENABLED="true",
        TRACELOOP_TRACE_CONTENT=model_content,
        TRACELOOP_METRICS_ENABLED="false",
        OTLP_ENDPOINT="http://collector.invalid:4318",
    )
    logging.disable(logging.CRITICAL)
    sockets = []
    wire_requests = []
    canary = "SYNTHETIC_EE1A_" + "SECRET_VALUE"
    # No credential syntax: this must withhold arbitrary private prose, not
    # merely strings recognized by a token-pattern blacklist.
    secret_error = "private customer note " + canary + " " + "padding " * 50

    def deny_socket(*_args, **_kwargs):
        sockets.append(True)
        raise AssertionError("network forbidden")

    with ExitStack() as stack:
        stack.enter_context(patch.object(socket.socket, "connect", deny_socket))
        stack.enter_context(patch.object(socket.socket, "connect_ex", deny_socket))
        stack.enter_context(patch.object(socket, "create_connection", deny_socket))
        stack.enter_context(
            patch.object(socket, "gethostname", lambda: "synthetic-host")
        )
        import requests
        from google.protobuf.json_format import MessageToDict
        from opentelemetry import context, metrics, trace
        from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
            ExportMetricsServiceRequest,
        )
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
            ExportTraceServiceRequest,
        )

        def collector_send(_session, request, **_kwargs):
            url = urlparse(request.url)
            if url.hostname != "collector.invalid":
                raise AssertionError("unexpected HTTP destination")
            if url.path == "/v1/traces":
                message = ExportTraceServiceRequest()
            elif url.path == "/v1/metrics":
                message = ExportMetricsServiceRequest()
            else:
                raise AssertionError("unexpected OTLP path")
            if request.headers.get("Content-Encoding"):
                raise AssertionError("unexpected compressed fixture")
            message.ParseFromString(request.body)
            wire_requests.append((url.path, MessageToDict(message)))
            response = requests.Response()
            response.status_code = 200
            response._content = b""
            response.request = request
            return response

        stack.enter_context(patch.object(requests.Session, "send", collector_send))
        import anthropic
        import anthropic._base_client as anthropic_base
        import httpx
        import openai

        import gptme.telemetry as telemetry

        telemetry.init_telemetry(
            service_name="synthetic-ee1a-privacy",
            enable_flask_instrumentation=False,
            enable_requests_instrumentation=False,
            enable_openai_instrumentation=True,
            enable_anthropic_instrumentation=True,
        )
        enabled = telemetry.is_telemetry_enabled()
        context.attach(
            context.set_value("override_enable_content_tracing", context_content)
        )
        provider_errors = []

        @telemetry.trace_function("offline.function.failure")
        def fail():
            raise ValueError(secret_error)

        try:
            fail()
        except ValueError:
            pass
        telemetry.record_tool_call(
            "offline",
            duration=0.1,
            success=False,
            error_type="ValueError",
            error_message=secret_error,
        )
        telemetry.record_hook_call(
            "offline",
            "test",
            False,
            0.1,
            success=False,
            error_type="ValueError",
            error_message=secret_error,
        )
        telemetry.record_tool_call(
            "custom",
            duration=0.2,
            success=False,
            error_type=canary,
            error_message=secret_error,
        )
        provider_calls = []
        for family in ("openai", "anthropic"):
            transport = (
                getattr(anthropic_base, "httpx2", httpx)
                if family == "anthropic"
                else httpx
            )

            def handler(request, family=family, transport=transport):
                provider_calls.append(family)
                return transport.Response(
                    400,
                    json={
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": secret_error,
                        },
                    },
                    request=request,
                )

            with transport.Client(transport=transport.MockTransport(handler)) as client:
                try:
                    if family == "openai":
                        openai.OpenAI(
                            api_key="synthetic-not-a-real-key",
                            max_retries=0,
                            http_client=client,
                        ).chat.completions.create(
                            model="synthetic-model",
                            messages=[{"role": "user", "content": "benign fixture"}],
                        )
                    else:
                        anthropic.Anthropic(
                            api_key="synthetic-not-a-real-key",
                            max_retries=0,
                            http_client=client,
                        ).messages.create(
                            model="synthetic-model",
                            max_tokens=1,
                            messages=[{"role": "user", "content": "benign fixture"}],
                        )
                except (openai.BadRequestError, anthropic.BadRequestError):
                    provider_errors.append(family)
        cast(Any, trace.get_tracer_provider()).force_flush()
        cast(Any, metrics.get_meter_provider()).force_flush()
        telemetry.shutdown_telemetry()

    spans: list[str] = []
    span_objects: list[dict] = []
    metric_names: set[str] = set()
    leaks = []

    def inspect(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                inspect(child, path + "." + key)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                inspect(child, f"{path}.{index}")
        elif isinstance(value, str) and canary in value:
            leaks.append(path)

    for index, (signal, body) in enumerate(wire_requests):
        inspect(body, f"request.{index}{signal}")
        for resource in body.get("resourceSpans", []):
            for scope in resource.get("scopeSpans", []):
                span_objects.extend(scope.get("spans", []))
                spans.extend(span["name"] for span in scope.get("spans", []))
        for resource in body.get("resourceMetrics", []):
            for scope in resource.get("scopeMetrics", []):
                metric_names.update(
                    metric["name"] for metric in scope.get("metrics", [])
                )
    expected_spans = {
        "offline.function.failure",
        "tool.offline",
        "hook.test.offline",
        "openai.chat",
        "anthropic.chat",
    }
    expected_metrics = {"gptme_tool_calls", "gptme_tool_duration_seconds"}
    coverage = (
        enabled
        and expected_spans <= set(spans)
        and expected_metrics <= metric_names
        and provider_calls == ["openai", "anthropic"]
        and provider_errors == ["openai", "anthropic"]
    )
    by_name = {span["name"]: span for span in span_objects}
    # Numeric measurements, classification, exception markers and correlation
    # survive. Checking only span names would permit a hollowed-out pipeline.
    for span in span_objects:
        assert span["traceId"] and span["spanId"]
        assert int(span["endTimeUnixNano"]) >= int(span["startTimeUnixNano"])
    function = by_name["offline.function.failure"]
    assert function["status"]["code"] == "STATUS_CODE_ERROR"
    assert any(event["name"] == "exception" for event in function["events"])
    attrs = {a["key"]: a["value"] for a in function["attributes"]}
    assert attrs["function.error.type"] == {"stringValue": "ValueError"}
    assert attrs["function.result.success"] == {"boolValue": False}
    tool_attrs = {a["key"]: a["value"] for a in by_name["tool.offline"]["attributes"]}
    assert tool_attrs["tool.duration_seconds"] == {"doubleValue": 0.1}
    assert tool_attrs["tool.success"] == {"boolValue": False}
    expected_content = error_content.lower() == "true"
    for name in expected_spans:
        assert (canary in json.dumps(by_name[name])) == expected_content, name
    for name in ("openai.chat", "anthropic.chat", "offline.function.failure"):
        span = by_name[name]
        assert span["status"]["code"] == "STATUS_CODE_ERROR", name
        exception = next(
            event for event in span["events"] if event["name"] == "exception"
        )
        event_attrs = {a["key"]: a["value"] for a in exception["attributes"]}
        expected_type = (
            "ValueError" if name == "offline.function.failure" else "BadRequestError"
        )
        if not expected_content:
            assert event_attrs["exception.type"] == {"stringValue": expected_type}
            assert event_attrs["exception.escaped"] == {"boolValue": False}
            assert "exception.message" not in event_attrs
            assert "exception.stacktrace" not in event_attrs
    for _signal, body in wire_requests:
        for resource in body.get("resourceMetrics", []):
            for scope in resource.get("scopeMetrics", []):
                for metric in scope.get("metrics", []):
                    if metric["name"] not in expected_metrics:
                        continue
                    data = metric.get("sum", metric.get("histogram"))
                    for point in data["dataPoints"]:
                        labels = {a["key"]: a["value"] for a in point["attributes"]}
                        assert "error_message" not in labels
                        assert labels["error_type"] in (
                            {"stringValue": "Error"},
                            {"stringValue": "ValueError"},
                        )
                        if metric["name"] == "gptme_tool_calls":
                            assert int(point["asInt"]) >= 1
                        else:
                            assert int(point["count"]) >= 1 and point["sum"] > 0
    if not expected_content:
        assert "message" not in function["status"]
        assert "function.error.message" not in attrs
        custom_attrs = {
            a["key"]: a["value"] for a in by_name["tool.custom"]["attributes"]
        }
        assert custom_attrs["tool.error.type"] == {"stringValue": "Error"}
    trace_leaks = [path for path in leaks if "/v1/traces" in path]
    metric_leaks = [path for path in leaks if "/v1/metrics" in path]
    expected_content = error_content.lower() == "true"
    return {
        "passed": coverage
        and not sockets
        and not metric_leaks
        and bool(trace_leaks) == expected_content,
        "trace_secret_survives": bool(trace_leaks),
        "metric_secret_survives": bool(metric_leaks),
        "coverage_complete": coverage,
        "imported_telemetry_path": telemetry.__file__,
        "boundary": "serialized OTLP HTTP request immediately before transport",
        "network_attempts": len(sockets),
        "source_spans_present": {
            name: name in spans for name in sorted(expected_spans)
        },
        "source_metrics_present": {
            name: name in metric_names for name in sorted(expected_metrics)
        },
        "synthetic_secret_survives": bool(leaks),
        "leaking_field_paths": sorted(set(leaks)),
        "intercepted_requests": len(wire_requests),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    try:
        result = run(args.source)
    except Exception as error:
        result = {"passed": False, "probe_error_type": type(error).__name__}
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 1)
