"""A base URL that serves a web page says so, instead of retrying or crashing."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gptme import llm
from gptme.cli.fatal_error import _format_fatal_error, _is_users_to_fix
from gptme.config import Config, set_config
from gptme.llm import is_llm_reply_error, llm_openai
from gptme.llm.llm_openai import NotAChatReplyError
from gptme.message import Message

SECRET = "pw-very-secret"


@pytest.fixture
def web_page(monkeypatch: pytest.MonkeyPatch):
    """A local server that answers every request with a web page."""
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.path)
            body = b"<!doctype html><html><body>Welcome</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    for name in ("OPENAI_API_BASE", "GPTME_TEST_MAX_RETRIES", "GPTME_LLM_MAX_RETRIES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    # Only the waiting is faked: a retried request would still reach the server.
    monkeypatch.setattr(llm_openai, "backoff_wait", lambda *a, **kw: False)
    monkeypatch.setattr(llm_openai, "clients", {})
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        # A login in the address must not reach the message, which is saved.
        monkeypatch.setenv(
            "OPENAI_BASE_URL",
            f"http://user:{SECRET}@127.0.0.1:{server.server_port}/{SECRET}",
        )
        set_config(Config())
        llm.init_llm("local")
        yield requests, server.server_port
        server.shutdown()
    set_config(Config())


# Without the fix a stream is retried with growing waits for minutes.
@pytest.mark.timeout(30)
@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_web_page_is_named_once(web_page: tuple[list[str], int], stream: bool) -> None:
    """A stream used to end without a finish reason and be retried for minutes."""
    with pytest.raises(NotAChatReplyError) as exc:
        reply = llm.reply([Message("user", "hi")], "local/m", stream=stream)
        if not isinstance(reply, Message):
            "".join(reply)

    assert web_page[0] == [f"/{SECRET}/chat/completions"]
    error = exc.value
    assert "with a web page, not a chat reply" in str(error)
    assert "usually ends in /v1" in str(error)
    assert SECRET not in str(error)
    assert f"answered http://127.0.0.1:{web_page[1]} with" in str(error)
    # A mistyped address: report it and keep the chat, as for a rejected key.
    assert is_llm_reply_error(error)
    assert _is_users_to_fix(error)
    assert _format_fatal_error(error) == str(error)
