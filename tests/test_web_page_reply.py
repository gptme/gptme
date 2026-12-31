"""A base URL that serves a web page says so, instead of retrying or crashing."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gptme import llm
from gptme.cli.fatal_error import _format_fatal_error, _is_users_to_fix
from gptme.config import Config, ProviderConfig, UserConfig, set_config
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
@pytest.mark.parametrize("provider", ["local", "site"])
def test_web_page_is_named_once(
    web_page: tuple[list[str], int], stream: bool, provider: str
) -> None:
    """A stream used to end without a finish reason and be retried for minutes."""
    if provider == "site":
        set_config(
            Config(
                user=UserConfig(
                    providers=[
                        ProviderConfig(
                            name="site",
                            base_url=str(llm_openai.clients["local"].base_url),
                            api_key="test-key",
                        )
                    ]
                )
            )
        )
        llm.init_llm(llm.CustomProvider(provider))
    with pytest.raises(NotAChatReplyError) as exc:
        reply = llm.reply([Message("user", "hi")], f"{provider}/m", stream=stream)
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


@pytest.mark.slow
@pytest.mark.timeout(30)
@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_builtin_web_page_does_not_suggest_changing_base_url(
    web_page: tuple[list[str], int], monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """Gemini's built-in /v1beta endpoint is not a mistyped custom address."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    llm.init_llm("gemini")
    client = llm_openai.clients["gemini"]
    if isinstance(client, llm_openai._LazyClient):
        client = client._materialize()
        llm_openai.clients["gemini"] = client
    assert str(client.base_url) == "https://generativelanguage.googleapis.com/v1beta/"
    # Exercise the real SDK and both reply paths, without contacting Gemini.
    client.base_url = f"http://127.0.0.1:{web_page[1]}/v1beta"
    with pytest.raises(NotAChatReplyError) as exc:
        reply = llm.reply(
            [Message("user", "hi")], "gemini/gemini-2.5-flash", stream=stream
        )
        if not isinstance(reply, Message):
            "".join(reply)

    assert web_page[0] == ["/v1beta/chat/completions"]
    assert "with a web page, not a chat reply" in str(exc.value)
    assert "Check the base URL" not in str(exc.value)
    assert "usually ends in /v1" not in str(exc.value)
