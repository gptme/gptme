"""The `test` commands must not print a key that the server repeats back."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.config import ProviderConfig
from gptme.llm import llm_openai

KEY = "made-up-key-0123456789"


@pytest.fixture
def server(monkeypatch):
    """A provider that refuses every request and repeats the key it was sent."""

    class Handler(BaseHTTPRequestHandler):
        status = 401

        def _refuse(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            sent = self.headers["Authorization"].removeprefix("Bearer ")
            body = json.dumps({"error": {"message": f"refused key {sent}, sorry"}})
            self.send_response(self.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())

        do_GET = do_POST = _refuse

        def log_message(self, *args):
            pass

    # A proxy in the environment must not answer for the server.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(llm_openai, "clients", {})
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{httpd.server_port}/v1", Handler
        httpd.shutdown()


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_models_test(server, monkeypatch, flags):
    url, _ = server
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)

    result = CliRunner().invoke(main, ["models", "test", "local/m", *flags])

    assert result.exit_code == 1, result.output
    assert "refused key [REDACTED], sorry" in result.output
    assert KEY not in result.output + result.stderr


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_models_test_says_why_the_setup_failed(monkeypatch, flags):
    """No request was sent, for example because the provider's key is unset."""

    def fail(provider):
        raise KeyError("Missing environment variable MINE_API_KEY")

    monkeypatch.setattr("gptme.llm.init_llm", fail)

    result = CliRunner().invoke(main, ["models", "test", "local/m", *flags])

    assert isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == 1
    assert "Missing environment variable MINE_API_KEY" in result.output


@pytest.mark.parametrize("status", [401, 404])
def test_providers_test(server, monkeypatch, status):
    url, handler = server
    monkeypatch.setattr(handler, "status", status)
    config = Mock()
    config.user.providers = [ProviderConfig(name="mine", base_url=url, api_key=KEY)]
    monkeypatch.setattr("gptme.cli.util.get_config", lambda: config)

    result = CliRunner().invoke(main, ["providers", "test", "mine"])

    assert result.exit_code == 1, result.output
    assert "refused key [REDACTED], sorry" in result.output
    assert KEY not in result.output + result.stderr
