"""Tests for telemetry functionality."""

import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


def _has_telemetry_deps():
    """Check if telemetry dependencies are installed."""
    return (
        importlib.util.find_spec("opentelemetry") is not None
        and importlib.util.find_spec("prometheus_client") is not None
    )


def test_telemetry_import_with_blocked_optional_dependency() -> None:
    """An import hook rejecting telemetry must behave like an absent extra."""
    code = """
import importlib.util
from unittest.mock import patch

with patch.object(importlib.util, "find_spec", side_effect=ModuleNotFoundError("opentelemetry")):
    from gptme.util._telemetry import (
        TELEMETRY_AVAILABLE, TELEMETRY_IMPORT_ERROR, init_telemetry, is_telemetry_enabled,
    )

assert not TELEMETRY_AVAILABLE
assert TELEMETRY_IMPORT_ERROR == "opentelemetry packages not installed"
init_telemetry()
assert not is_telemetry_enabled()
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "GPTME_TELEMETRY_ENABLED": "true"},
        check=True,
        timeout=30,
    )


def test_telemetry_imports_lazy():
    """Importing gptme.telemetry must not eagerly import opentelemetry.

    Locks in the lazy-load contract: heavy opentelemetry packages should only
    load when init_telemetry() actually runs (i.e. when GPTME_TELEMETRY_ENABLED).
    Regression guard for the import-guard-vs-lazy-load fix.
    """
    code = (
        "import gptme.telemetry, gptme.util._telemetry, sys; "
        "leaked = [m for m in sys.modules if m == 'opentelemetry' or "
        "m.startswith('opentelemetry.')]; "
        "assert not leaked, f'opentelemetry eagerly imported: {leaked[:5]}'"
    )
    subprocess.check_call([sys.executable, "-c", code])


@pytest.mark.slow
@pytest.mark.parametrize(
    ("content_setting", "context_override"),
    [
        (None, False),
        ("", False),
        ("false", False),
        ("true", False),
        ("TrUe", False),
        ("false", True),
    ],
)
def test_sdk_content_capture_policy(
    content_setting: str | None, context_override: bool
) -> None:
    """Actual initialization preserves SDK metadata and requires content opt-in."""
    for dependency in (
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        "opentelemetry.instrumentation.flask",
        "opentelemetry.instrumentation.requests",
        "opentelemetry.instrumentation.openai",
        "opentelemetry.instrumentation.anthropic",
        "opentelemetry.instrumentation.threading",
    ):
        pytest.importorskip(dependency)
    code = """
import json
import os
from unittest.mock import patch

import httpx
import httpx2
from anthropic import Anthropic
from openai import OpenAI
from opentelemetry import context
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from gptme.util._telemetry import init_telemetry, is_telemetry_enabled, shutdown_telemetry

prompt = "SYNTHETIC_PRIVATE_PROMPT"
completion = "SYNTHETIC_PRIVATE_COMPLETION"
exporter = InMemorySpanExporter()
reader = InMemoryMetricReader()
requests = []

def respond(request):
    assert request.url.host == "synthetic.invalid"
    assert prompt in request.content.decode()
    requests.append(request.url.path)
    if request.url.path.endswith("/chat/completions"):
        body = {
            "id": "chatcmpl-synthetic", "object": "chat.completion", "created": 1,
            "model": "synthetic-model",
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": completion}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
    else:
        assert request.url.path.endswith("/messages")
        body = {
            "id": "msg-synthetic", "type": "message", "role": "assistant",
            "model": "synthetic-model", "stop_reason": "end_turn", "stop_sequence": None,
            "content": [{"type": "text", "text": completion}],
            "usage": {"input_tokens": 10, "output_tokens": 2},
        }
    transport = httpx2 if isinstance(request, httpx2.Request) else httpx
    return transport.Response(200, json=body)

# Replace only the export boundary, keeping gptme's providers and SDK setup real.
# Any accidental provider/collector traffic fails even during shutdown.
with (
    patch("socket.socket.connect", side_effect=AssertionError("Unexpected network")) as connect,
    patch("gptme.util._telemetry_privacy.ErrorSafeOTLPSpanExporter",
          return_value=exporter),
    patch("opentelemetry.sdk.trace.export.BatchSpanProcessor",
          side_effect=lambda exporter, **kwargs: SimpleSpanProcessor(exporter)),
    patch("opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter"),
    patch("opentelemetry.sdk.metrics.export.PeriodicExportingMetricReader",
          return_value=reader),
):
    init_telemetry(enable_flask_instrumentation=False, enable_requests_instrumentation=False)
    assert is_telemetry_enabled(), "Initialization failed"
    assert os.environ["TRACELOOP_TRACE_CONTENT"] == os.environ["TEST_EXPECT_SETTING"]
    override = os.environ["TEST_CONTEXT_OVERRIDE"] == "true"
    token = context.attach(context.set_value("override_enable_content_tracing", override))
    try:
        for sdk in (OpenAI, Anthropic):
            exporter.clear()
            transport = httpx if sdk is OpenAI else httpx2
            with sdk(api_key="synthetic-not-a-key", base_url="https://synthetic.invalid/v1",
                     max_retries=0,
                     http_client=transport.Client(transport=transport.MockTransport(respond))) as client:
                if sdk is OpenAI:
                    response = client.chat.completions.create(
                        model="synthetic-model", messages=[{"role": "user", "content": prompt}])
                    assert response.choices[0].message.content == completion
                else:
                    response = client.messages.create(model="synthetic-model", max_tokens=20,
                        messages=[{"role": "user", "content": prompt}])
                    assert response.content[0].text == completion
            spans = exporter.get_finished_spans()
            assert len(spans) == 1, (sdk, [span.name for span in spans])
            span = spans[0]
            attrs = dict(span.attributes)
            assert span.name == ("openai.chat" if sdk is OpenAI else "anthropic.chat")
            assert attrs["gen_ai.request.model"] == "synthetic-model"
            assert attrs["gen_ai.response.model"] == "synthetic-model"
            assert attrs["gen_ai.usage.input_tokens"] == 10
            assert attrs["gen_ai.usage.output_tokens"] == 2
            captured = json.dumps({"attributes": attrs, "events": [
                dict(event.attributes or {}) for event in span.events]})
            expected = os.environ["TEST_EXPECT_CONTENT"] == "true"
            assert (prompt in captured) == expected, (sdk, "prompt", captured)
            assert (completion in captured) == expected, (sdk, "completion", captured)
    finally:
        context.detach(token)
        shutdown_telemetry()
    assert len(requests) == 2
    connect.assert_not_called()
"""
    env = {**os.environ, "GPTME_TELEMETRY_ENABLED": "true"}
    env.pop("TRACELOOP_TRACE_CONTENT", None)
    if content_setting is not None:
        env["TRACELOOP_TRACE_CONTENT"] = content_setting
    env["TEST_EXPECT_SETTING"] = content_setting or "false"
    env["TEST_CONTEXT_OVERRIDE"] = str(context_override).lower()
    env["TEST_EXPECT_CONTENT"] = str(
        context_override or (content_setting or "").lower() == "true"
    ).lower()
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_disabled_telemetry_preserves_content_setting() -> None:
    """Disabled initialization leaves SDK imports and content policy untouched."""
    code = """
import os
import sys
from gptme.util._telemetry import init_telemetry

init_telemetry()
assert "TRACELOOP_TRACE_CONTENT" not in os.environ
assert not any(name == "opentelemetry" or name.startswith("opentelemetry.")
               for name in sys.modules)
"""
    env = {**os.environ, "GPTME_TELEMETRY_ENABLED": "false"}
    env.pop("TRACELOOP_TRACE_CONTENT", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=30)


@pytest.mark.slow
@pytest.mark.skipif(
    not _has_telemetry_deps(),
    reason="Requires telemetry dependencies (opentelemetry, prometheus_client)",
)
def test_telemetry_startup_preserves_json_stdout():
    """Startup runs before chat selects JSON output; diagnostics belong on stderr."""
    for dependency in (
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        "opentelemetry.instrumentation.flask",
        "opentelemetry.instrumentation.requests",
        "opentelemetry.instrumentation.openai",
        "opentelemetry.instrumentation.anthropic",
        "opentelemetry.instrumentation.threading",
    ):
        pytest.importorskip(dependency)
    code = """
from unittest.mock import patch
from gptme.init import init_logging
from gptme.message import Message, print_msg, set_output_format
from gptme.util._telemetry import init_telemetry, is_telemetry_enabled, shutdown_telemetry

init_logging(False, stderr=True)
with (
    patch("opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter.export"),
    patch("opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter.export"),
):
    init_telemetry(
        enable_flask_instrumentation=False,
        enable_requests_instrumentation=False,
        enable_openai_instrumentation=False,
        enable_anthropic_instrumentation=False,
        interactive=False,
    )
    assert is_telemetry_enabled()
    set_output_format("json")
    print_msg(Message("assistant", "review complete"))
    shutdown_telemetry()
"""
    # A separate process isolates OpenTelemetry's global providers and threads.
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "GPTME_TELEMETRY_ENABLED": "true",
            "OTLP_ENDPOINT": "http://localhost:4318",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(events) == 1
    assert events[0]["role"] == "assistant"
    assert events[0]["content"] == "review complete"
    assert "Using OTLP" in result.stderr


@pytest.mark.slow
@pytest.mark.skipif(
    not _has_telemetry_deps(),
    reason="Requires telemetry dependencies (opentelemetry, prometheus_client)",
)
def test_telemetry_startup_preserves_json_stdout_after_auto_switch():
    """Auto-switched noninteractive path must not contaminate JSON stdout either.

    When stdin is not a TTY and prompts are supplied, the CLI initially
    configures logging for stdout (interactive mode), then auto-switches to
    noninteractive and re-inits logging to stderr.  Telemetry is initialised
    after that re-init, so its INFO banner must also land on stderr.
    """
    for dependency in (
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        "opentelemetry.instrumentation.flask",
        "opentelemetry.instrumentation.requests",
        "opentelemetry.instrumentation.openai",
        "opentelemetry.instrumentation.anthropic",
        "opentelemetry.instrumentation.threading",
    ):
        pytest.importorskip(dependency)
    code = """
from unittest.mock import patch
from gptme.init import init_logging
from gptme.message import Message, print_msg, set_output_format
from gptme.util._telemetry import init_telemetry, is_telemetry_enabled, shutdown_telemetry

# Simulate the CLI's interactive startup (stderr=False routes logs to stdout).
init_logging(False, stderr=False)
# Simulate the auto-switch: stdin not a TTY + prompts supplied.
init_logging(False, stderr=True)
with (
    patch("opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter.export"),
    patch("opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter.export"),
):
    init_telemetry(
        enable_flask_instrumentation=False,
        enable_requests_instrumentation=False,
        enable_openai_instrumentation=False,
        enable_anthropic_instrumentation=False,
        interactive=False,
    )
    assert is_telemetry_enabled()
    set_output_format("json")
    print_msg(Message("assistant", "review complete"))
    shutdown_telemetry()
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "GPTME_TELEMETRY_ENABLED": "true",
            "OTLP_ENDPOINT": "http://localhost:4318",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(events) == 1
    assert events[0]["role"] == "assistant"
    assert events[0]["content"] == "review complete"
    assert "Using OTLP" in result.stderr


def test_calculate_llm_cost_resolves_anthropic_short_alias():
    """Anthropic short aliases should use Anthropic pricing metadata."""
    from gptme.telemetry import _calculate_llm_cost

    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "cache_creation_tokens": 2000,
        "cache_read_tokens": 3000,
    }

    alias_cost = _calculate_llm_cost(
        provider="anthropic",
        model="claude-haiku-4-5",
        **usage,
    )
    dated_cost = _calculate_llm_cost(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        **usage,
    )

    assert alias_cost > 0
    assert alias_cost == pytest.approx(dated_cost)


@pytest.mark.parametrize(
    ("provider", "expected"), [("openai", 0.01), ("openai-subscription", 0.0)]
)
def test_gpt_6_1_sol_cached_input_cost(provider: str, expected: float) -> None:
    """Sol cache reads cost $0.10/MTok on the API and zero extra on subscription."""
    from gptme.telemetry import _calculate_llm_cost

    assert _calculate_llm_cost(
        provider, "gpt-6.1-sol", cache_read_tokens=100_000
    ) == pytest.approx(expected)


@pytest.mark.parametrize("model", ["claude-fable-5-1", "claude-fable-5-1-20260901"])
def test_calculate_llm_cost_fable51_cache_read_price(model: str):
    """Fable 5.1 reads cached input at $0.25/MTok, with unchanged writes."""
    from gptme.telemetry import _calculate_llm_cost

    assert _calculate_llm_cost(
        provider="anthropic",
        model=model,
        input_tokens=1000,
        output_tokens=100,
        cache_creation_tokens=2000,
        cache_read_tokens=3000,
    ) == pytest.approx(0.010 + 0.005 + 0.025 + 0.00075)


@pytest.mark.parametrize("output_tokens", [0, 100])
def test_calculate_llm_cost_fully_cached_fable51(output_tokens: int):
    """Zero uncached input or output does not make cache reads free."""
    from gptme.telemetry import _calculate_llm_cost

    assert _calculate_llm_cost(
        provider="anthropic",
        model="claude-fable-5-1",
        input_tokens=0,
        output_tokens=output_tokens,
        cache_read_tokens=3000,
    ) == pytest.approx(output_tokens * 50 / 1e6 + 0.00075)


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("anthropic", "claude-fable-5", 0.043),
        ("anthropic", "claude-haiku-4-5", 0.0043),
        ("openrouter", "anthropic/claude-haiku-4-5", 0.0043),
        ("openai", "gpt-4o", 0.01225),
        ("anthropic", "openai/gpt-4o", 0.01225),
    ],
)
def test_calculate_llm_cost_default_cache_prices(
    provider: str, model: str, expected: float
):
    """Models without an override keep their provider's existing cache rates."""
    from gptme.telemetry import _calculate_llm_cost

    assert _calculate_llm_cost(
        provider=provider,
        model=model,
        input_tokens=1000,
        output_tokens=100,
        cache_creation_tokens=2000,
        cache_read_tokens=3000,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("provider", "model", "usage", "expected"),
    [
        ("deepseek", "deepseek-flash", {"cache_read_tokens": 100_000}, 0.0003),
        ("deepseek", "deepseek-v4-flash", {"cache_read_tokens": 100_000}, 0.0003),
        ("deepseek", "deepseek-v4-pro", {"cache_read_tokens": 100_000}, 0.0022),
        ("openai", "gpt-5.5", {"cache_read_tokens": 100_000}, 0.05),
        ("xai", "grok-4.6", {"cache_read_tokens": 199_999}, 0.0999995),
        # From 200K prompt tokens the higher rates apply to the whole request.
        ("xai", "grok-4.6", {"cache_read_tokens": 200_000}, 0.2),
        (
            "xai",
            "grok-4.6",
            {
                "input_tokens": 50_000,
                "cache_read_tokens": 200_000,
                "output_tokens": 1_000,
            },
            0.412,
        ),
    ],
)
def test_calculate_llm_cost_published_cache_and_tier_prices(
    provider: str, model: str, usage: dict[str, int], expected: float
) -> None:
    from gptme.telemetry import _calculate_llm_cost

    assert _calculate_llm_cost(provider, model, **usage) == pytest.approx(expected)


def test_gpt_5_5_subscription_cache_read_price() -> None:
    """Subscription calls cost 0.0 at any price, so this reads the metadata."""
    from gptme.llm.models import get_model

    assert get_model("openai-subscription/gpt-5.5").price_cache_read == 0.5


@pytest.mark.parametrize(
    "model",
    [
        f"{route}/{name}"
        for route in ("xai", "grok-subscription", "openrouter/x-ai")
        for name in ("grok-4.7", "grok-4.6")
    ],
)
def test_grok_prices_are_the_same_on_every_route(model: str) -> None:
    from gptme.llm.models import MODELS, get_model

    provider, name = model.split("/", 1)
    static = {str(p): models for p, models in MODELS.items()}
    assert name in static[provider]  # listed, not borrowed from a neighbour
    meta = get_model(model)
    assert meta.effective_prices(199_999) == (2, 6, 0.5)
    assert meta.effective_prices(200_000) == (4, 12, 1)


def test_openrouter_deepseek_v4_pro_0813_cache_read_price() -> None:
    from gptme.llm.models import get_model

    meta = get_model("openrouter/deepseek/deepseek-v4-pro-0813")
    assert meta.price_cache_read == 0.022


@pytest.mark.parametrize("provider", ["sample", "myllm"])
@pytest.mark.parametrize(
    ("price_input", "price_cache_read", "expected"),
    [(3.0, None, 0.15), (3.0, 0.0, 0.0), (3.0, 0.3, 0.03), (0.0, None, 0.0)],
)
def test_calculate_llm_cost_namespaced_provider_cache_default(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    price_input: float,
    price_cache_read: float | None,
    expected: float,
) -> None:
    """Priced providers share the cache fallback; explicit rates still win."""
    from gptme.llm.models.types import ModelMeta
    from gptme.telemetry import _calculate_llm_cost

    meta = ModelMeta(
        provider="unknown",
        model=f"{provider}/priced-model",
        context=128_000,
        price_input=price_input,
        price_cache_read=price_cache_read,
    )

    def get_model(name: str) -> ModelMeta:
        assert name == meta.model
        return meta

    monkeypatch.setattr("gptme.llm.models.get_model", get_model)
    assert _calculate_llm_cost(
        provider=provider,
        model="priced-model",
        input_tokens=0,
        cache_read_tokens=100_000,
    ) == pytest.approx(expected)


def test_calculate_llm_cost_subscription_with_cache_price(monkeypatch):
    """An explicit cache rate must not add marginal cost to a subscription."""
    from dataclasses import replace

    from gptme.llm.models import get_model
    from gptme.telemetry import _calculate_llm_cost

    meta = replace(get_model("anthropic/claude-fable-5-1"), pricing_type="subscription")
    monkeypatch.setattr("gptme.llm.models.get_model", lambda _: meta)
    assert (
        _calculate_llm_cost(
            provider="anthropic",
            model=meta.model,
            input_tokens=1000,
            output_tokens=100,
            cache_creation_tokens=2000,
            cache_read_tokens=3000,
        )
        == 0.0
    )


@pytest.mark.skipif(
    not _has_telemetry_deps(),
    reason="Requires telemetry dependencies (opentelemetry, prometheus_client)",
)
def test_init_telemetry_with_pushgateway(monkeypatch):
    """Test telemetry initialization with Pushgateway."""
    import time

    monkeypatch.setenv("GPTME_TELEMETRY_ENABLED", "true")
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://localhost:9091")

    # Mock push_to_gateway at the prometheus_client level
    with patch("prometheus_client.push_to_gateway") as mock_push:
        mock_push.return_value = None

        from gptme.util._telemetry import init_telemetry, shutdown_telemetry

        # Initialize telemetry
        init_telemetry()

        # Wait a bit for the first push
        time.sleep(0.1)

        # Verify setup was successful (push_to_gateway should be callable)
        # Note: The actual push happens in a background thread with 30s interval
        # so we don't check for actual calls here

        # Cleanup
        shutdown_telemetry()


@pytest.mark.skipif(
    not _has_telemetry_deps(),
    reason="Requires telemetry dependencies (opentelemetry, prometheus_client)",
)
def test_pushgateway_periodic_push(monkeypatch):
    """Test that metrics are pushed periodically to Pushgateway."""
    import time

    monkeypatch.setenv("GPTME_TELEMETRY_ENABLED", "true")
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://localhost:9091")

    with patch("prometheus_client.push_to_gateway") as mock_push:
        mock_push.return_value = None

        from gptme.util._telemetry import init_telemetry, shutdown_telemetry

        # Initialize telemetry with Pushgateway
        init_telemetry()

        # Wait briefly to ensure thread starts
        time.sleep(0.5)

        # The periodic push thread should be running
        # (actual push happens every 30s, so we won't see calls in this short test)

        # Cleanup
        shutdown_telemetry()


def test_connection_error_filter_truncates_read_timeout_traceback():
    """Timeout-style OTLP export errors should be reduced to one-line noise."""
    from gptme.util._telemetry import TelemetryConnectionErrorFilter

    class ReadTimeout(Exception):
        pass

    record = logging.LogRecord(
        name="opentelemetry.sdk._shared_internal",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Exception while exporting Span.",
        args=("stale-format-arg",),
        exc_info=(ReadTimeout, ReadTimeout("read timed out"), None),
    )

    filter_ = TelemetryConnectionErrorFilter(cooldown_seconds=300.0)

    assert filter_.filter(record) is True
    assert record.exc_info is None
    assert record.exc_text is None
    assert record.args == ()
    assert (
        record.msg == "Telemetry export failed (will suppress further): read timed out"
    )


def test_connection_error_filter_debounces_repeated_timeouts():
    """Repeated OTLP timeout errors should be suppressed inside the cooldown."""
    from gptme.util._telemetry import TelemetryConnectionErrorFilter

    class ReadTimeout(Exception):
        pass

    filter_ = TelemetryConnectionErrorFilter(cooldown_seconds=300.0)
    first = logging.LogRecord(
        name="opentelemetry.sdk._shared_internal",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Exception while exporting Span.",
        args=("stale-format-arg",),
        exc_info=(ReadTimeout, ReadTimeout("read timed out"), None),
    )
    second = logging.LogRecord(
        name="opentelemetry.sdk._shared_internal",
        level=logging.ERROR,
        pathname=__file__,
        lineno=2,
        msg="Exception while exporting Span.",
        args=("stale-format-arg",),
        exc_info=(ReadTimeout, ReadTimeout("read timed out"), None),
    )

    assert filter_.filter(first) is True
    assert filter_.filter(second) is False


def test_record_hook_call_records_span():
    """Hook spans should preserve timing and attributes for tracing."""
    from gptme.telemetry import record_hook_call

    class FakeSpan:
        def __init__(self, name, start_time=None):
            self.name = name
            self.start_time = start_time
            self.attributes = {}
            self.events = []
            self.end_time = None

        def set_attribute(self, key, value):
            self.attributes[key] = value

        def add_event(self, name, attributes=None):
            self.events.append((name, attributes))

        def end(self, end_time=None):
            self.end_time = end_time

    class FakeTracer:
        def __init__(self):
            self.spans = []

        def start_span(self, name, **kwargs):
            span = FakeSpan(name, kwargs.get("start_time"))
            self.spans.append(span)
            return span

    tracer = FakeTracer()

    with (
        patch("gptme.telemetry.is_telemetry_enabled", return_value=True),
        patch("gptme.telemetry.get_telemetry_objects", return_value={"tracer": tracer}),
        patch("gptme.telemetry.enrich_span_with_context"),
    ):
        record_hook_call(
            hook_name="hook-a",
            hook_type="step.pre",
            async_mode=False,
            duration=1.25,
            success=False,
            error_type="ValueError",
            error_message="bad hook",
            start_time_ns=123,
        )

    assert len(tracer.spans) == 1
    span = tracer.spans[0]
    assert span.name == "hook.step.pre.hook-a"
    assert span.start_time == 123
    assert span.end_time == 1_250_000_123
    assert span.attributes["hook.name"] == "hook-a"
    assert span.attributes["hook.type"] == "step.pre"
    assert span.attributes["hook.async_mode"] is False
    assert span.attributes["hook.success"] is False
    assert span.attributes["hook.duration_seconds"] == 1.25
    assert span.attributes["hook.error.type"] == "ValueError"
    assert span.attributes["hook.error.message"] == "bad hook"
    assert span.events == [
        (
            "hook_failed",
            {
                "hook": "hook-a",
                "hook_type": "step.pre",
                "error_type": "ValueError",
            },
        )
    ]


def test_otlp_timeout_seconds_default_when_unset(monkeypatch):
    """Unset OTEL_EXPORTER_OTLP_TIMEOUT falls back to the provided default."""
    from gptme.util._telemetry import _otlp_timeout_seconds

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TIMEOUT", raising=False)
    assert _otlp_timeout_seconds(default=10.0) == 10.0
    assert _otlp_timeout_seconds(default=5.0) == 5.0


def test_otlp_timeout_seconds_honors_env_milliseconds(monkeypatch):
    """OTEL_EXPORTER_OTLP_TIMEOUT is read in milliseconds and converted to seconds."""
    from gptme.util._telemetry import _otlp_timeout_seconds

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1000")
    assert _otlp_timeout_seconds(default=10.0) == 1.0
    # Same env value applies regardless of the default (fast-fail override).
    assert _otlp_timeout_seconds(default=5.0) == 1.0


def test_otlp_timeout_seconds_invalid_falls_back(monkeypatch):
    """A non-integer env value falls back to the default instead of raising."""
    from gptme.util._telemetry import _otlp_timeout_seconds

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "not-a-number")
    assert _otlp_timeout_seconds(default=10.0) == 10.0


def test_otlp_timeout_seconds_zero_falls_back(monkeypatch):
    """A zero timeout is spec-invalid (must be positive) and falls back to default."""
    from gptme.util._telemetry import _otlp_timeout_seconds

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "0")
    assert _otlp_timeout_seconds(default=10.0) == 10.0


def test_otlp_timeout_seconds_negative_falls_back(monkeypatch):
    """A negative timeout is spec-invalid and falls back to default with a warning."""
    from gptme.util._telemetry import _otlp_timeout_seconds

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "-1000")
    assert _otlp_timeout_seconds(default=10.0) == 10.0


def test_otlp_timeout_seconds_overflow_falls_back(monkeypatch):
    """An 'inf' value triggers OverflowError on int() and falls back to the default."""
    from gptme.util._telemetry import _otlp_timeout_seconds

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "inf")
    assert _otlp_timeout_seconds(default=10.0) == 10.0


def test_record_llm_request_keeps_values_out_of_labels(monkeypatch):
    """Token counts and cost must be counter values, not metric labels."""
    from unittest.mock import MagicMock

    from gptme import telemetry

    request_counter, cost_counter, token_counter = (
        MagicMock(),
        MagicMock(),
        MagicMock(),
    )
    objects = {
        "tracer": None,
        "llm_request_counter": request_counter,
        "llm_cost_counter": cost_counter,
        "token_counter": token_counter,
    }
    monkeypatch.setattr(telemetry, "is_telemetry_enabled", lambda: True)
    monkeypatch.setattr(telemetry, "get_telemetry_objects", lambda: objects)
    monkeypatch.setattr(telemetry, "_calculate_llm_cost", lambda **_: 0.0123)

    telemetry.record_llm_request(
        "anthropic",
        "claude-haiku-4-5",
        input_tokens=1000,
        output_tokens=100,
        total_tokens=1100,
    )

    request_counter.add.assert_called_once_with(
        1, {"provider": "anthropic", "model": "claude-haiku-4-5", "success": "true"}
    )
    cost_counter.add.assert_called_once_with(
        0.0123, {"provider": "anthropic", "model": "claude-haiku-4-5"}
    )
    token_counter.add.assert_any_call(1000, {"token_type": "input"})


@pytest.mark.slow
@pytest.mark.skipif(
    not _has_telemetry_deps(),
    reason="Requires telemetry dependencies (opentelemetry, prometheus_client)",
)
def test_llm_cost_exported_by_real_meter():
    """init_telemetry registers gptme_llm_cost_usd and a real meter exports it.

    Catches what the mock-counter test cannot: a missing registration, a wrong
    metric name, or a lost fractional value.
    """
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.metric_exporter")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    code = """
import json
from unittest.mock import patch
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

# Install our provider first; init_telemetry's later set_meter_provider is
# ignored by OpenTelemetry, so its instruments land on this in-memory reader.
reader = InMemoryMetricReader()
metrics.set_meter_provider(MeterProvider(metric_readers=[reader]))

from gptme import telemetry
from gptme.util._telemetry import init_telemetry, shutdown_telemetry

with (
    patch("opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter.export"),
    patch("opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter.export"),
    patch.object(telemetry, "_calculate_llm_cost", lambda **_: 0.0123),
):
    init_telemetry(
        enable_flask_instrumentation=False,
        enable_requests_instrumentation=False,
        enable_openai_instrumentation=False,
        enable_anthropic_instrumentation=False,
        interactive=False,
    )
    telemetry.record_llm_request(
        "anthropic", "claude-haiku-4-5", input_tokens=1000, output_tokens=100
    )
    points = {}
    for rm in reader.get_metrics_data().resource_metrics:
        for sm in rm.scope_metrics:
            for m in sm.metrics:
                points[m.name] = [
                    (dict(p.attributes), p.value) for p in m.data.data_points
                ]
    print(json.dumps(points))
    shutdown_telemetry()
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "GPTME_TELEMETRY_ENABLED": "true",
            "OTLP_ENDPOINT": "http://localhost:4318",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    points = json.loads(result.stdout.strip().splitlines()[-1])
    assert points["gptme_llm_cost_usd"] == [
        [{"provider": "anthropic", "model": "claude-haiku-4-5"}, 0.0123]
    ]
    # the request counter carries no token/cost labels
    [[labels, value]] = points["gptme_llm_requests"]
    assert labels == {
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        "success": "true",
    }
    assert value == 1
