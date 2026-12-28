"""The ?token= query fallback must not leak into access logs or span attributes."""

import logging
import threading
import time
import urllib.request

import pytest

flask = pytest.importorskip("flask", reason="install server extras (-E server)")

from werkzeug.serving import make_server

from gptme.util.url_redaction import (
    QueryTokenFilter,
    install_werkzeug_token_redaction,
    redact_url_token,
)

SECRET = "srv-secret-token-74ab"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            f"/api/v2/conversations?token={SECRET}",
            "/api/v2/conversations?token=REDACTED",
        ),
        (f"/x?a=1&token={SECRET}&b=2", "/x?a=1&token=REDACTED&b=2"),
        (f"/x?Token={SECRET}", "/x?Token=REDACTED"),
        (f"/x?%74oken={SECRET}", "/x?%74oken=REDACTED"),
        (f"/x?a=1;token={SECRET}", "/x?a=1;token=REDACTED"),
        ("/x?token=ab;cd'ef\"gh&b=2", "/x?token=REDACTED&b=2"),
        (f"/x?a=?token={SECRET}", "/x?a=?token=REDACTED"),
        (f"token={SECRET}&b=2", "token=REDACTED&b=2"),
        (
            (
                "/preview/6080/~ticket/gptme-pvt-aB_-9/vnc.html?path=preview%2F6080%2F"
                "~ticket%2Fgptme-pvt-aB_-9%2Fwebsockify"
            ),
            (
                "/preview/6080/~ticket/gptme-pvt-REDACTED/vnc.html?path=preview%2F6080%2F"
                "~ticket%2Fgptme-pvt-REDACTED%2Fwebsockify"
            ),
        ),
        ("/x?mytoken=keep&a=1", "/x?mytoken=keep&a=1"),
        ("/x?a=1", "/x?a=1"),
    ],
)
def test_redact_url_token(text: str, expected: str) -> None:
    assert redact_url_token(text) == expected


def test_long_address_does_not_block_the_server() -> None:
    """The filter sees every request, also those without a login."""
    start = time.perf_counter()
    for part in ("?", "?a", "&token=", "token=?", "gptme-pvt-"):
        redact_url_token("/" + part * (60_000 // len(part)))
    assert time.perf_counter() - start < 2


def test_filter_redacts_message_and_args() -> None:
    record = logging.LogRecord(
        "werkzeug",
        logging.INFO,
        "",
        0,
        '"GET %s HTTP/1.1" %s -',
        (f"/a?token={SECRET}", "200"),
        None,
    )
    assert QueryTokenFilter().filter(record)
    assert SECRET not in record.getMessage()


def test_access_log_line_never_contains_query_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = flask.Flask(__name__)

    @app.route("/ping")
    def ping() -> str:
        return "ok"

    install_werkzeug_token_redaction()
    install_werkzeug_token_redaction()  # idempotent
    assert (
        sum(
            isinstance(f, QueryTokenFilter)
            for f in logging.getLogger("werkzeug").filters
        )
        == 1
    )
    server = make_server("127.0.0.1", 0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with caplog.at_level(logging.INFO, logger="werkzeug"):
            urllib.request.urlopen(
                f"http://127.0.0.1:{server.server_port}/ping?token={SECRET}%3B{SECRET}"
            ).read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "GET /ping?token=REDACTED" in logged
    assert SECRET not in logged


def test_url_attributes_redacted_in_exported_span() -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from opentelemetry.sdk.trace import ReadableSpan

    from gptme.util._telemetry_privacy import _without_url_tokens

    span = ReadableSpan(
        name="GET /s",
        attributes={
            "http.target": f"/api/v2/sessions?token={SECRET}",
            "url.query": f"token={SECRET}",
            "http.method": "GET",
        },
    )
    out = _without_url_tokens(span)
    assert out.attributes is not None
    assert out.attributes["http.target"] == "/api/v2/sessions?token=REDACTED"
    assert out.attributes["url.query"] == "token=REDACTED"
    assert out.attributes["http.method"] == "GET"
    assert SECRET in str(span.attributes)  # the live span is untouched

    clean = ReadableSpan(name="x", attributes={"http.target": "/x"})
    assert _without_url_tokens(clean) is clean
