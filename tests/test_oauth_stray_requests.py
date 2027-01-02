"""A stray request to the sign-in's local port must not end the sign-in.

An old browser tab, another local program or a web page can reach that port. Each
test runs a real sign-in with its real callback server and only fakes the provider.
"""

import http.client
import socket
import threading
import time
from collections.abc import Callable
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlparse

import pytest
import requests

STRAY = ["", "code=other", "code=other&state=old", "error=denied&state=old"]


@pytest.fixture
def port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port: int, target: str) -> int:
    deadline = time.monotonic() + 10
    while True:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", target)
            return conn.getresponse().status
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.02)
        finally:
            conn.close()


def _browser(
    port: int, stray: list[str], *, approve: bool = True
) -> tuple[Callable[[str], bool], Callable[[], list[int]]]:
    """A browser that sends the stray requests first, then the real callback.

    Also returns a function that waits for it and gives the answers it got.
    """
    statuses: list[int] = []
    threads: list[threading.Thread] = []

    def visit(auth_url: str) -> None:
        query = parse_qs(urlparse(auth_url).query)
        callback = query.get("redirect_uri") or query["callback_url"]
        path = urlparse(callback[0]).path
        statuses.append(_get(port, "/favicon.ico"))
        statuses.extend(_get(port, f"{path}?{q}") for q in stray)
        if not approve:
            return
        state = f"&state={query['state'][0]}" if "state" in query else ""
        statuses.append(_get(port, f"{path}?code=real{state}"))

    def open_url(auth_url: str) -> bool:
        threads.append(threading.Thread(target=visit, args=(auth_url,), daemon=True))
        threads[-1].start()
        return False

    def finish() -> list[int]:
        for thread in threads:
            thread.join(timeout=10)
        return statuses

    return open_url, finish


def _provider(**answer: object) -> Mock:
    response = Mock(status_code=200)
    response.json.return_value = answer
    return Mock(return_value=response)


def test_grok_registered_redirect_uri() -> None:
    """A working local round trip alone does not mean xAI accepts the URI."""
    from click.testing import CliRunner

    from gptme.cli.auth import main
    from gptme.llm import llm_grok_subscription as grok

    with (
        patch.object(grok, "_load_grok_cli_tokens", return_value=None),
        patch("gptme.util.loopback_server.LoopbackHTTPServer") as server,
    ):
        server.return_value.handle_request.side_effect = KeyboardInterrupt
        result = CliRunner().invoke(main, ["grok-subscription", "--no-browser"])

    expected = "http://127.0.0.1:56121/callback"
    assert expected in result.output  # port-forward hint
    url = next(
        line.strip()
        for line in result.output.splitlines()
        if grok.OAUTH_AUTH_URL in line
    )
    assert parse_qs(urlparse(url).query)["redirect_uri"] == [expected]
    assert server.call_args.args[0] == ("127.0.0.1", 56121)


@pytest.mark.slow  # real callback server
def test_grok_sign_in(port):
    from gptme.llm import llm_grok_subscription as grok

    browser, finish = _browser(port, STRAY)
    post = _provider(access_token="tok", refresh_token="r")
    with (
        patch.object(grok, "OAUTH_CALLBACK_PORT", port),
        patch.object(grok, "_load_grok_cli_tokens", return_value=None),
        patch("requests.post", post),
    ):
        auth = grok.oauth_authenticate(
            timeout=20, on_url_ready=browser, defer_save=lambda save: None
        )
    assert auth.access_token == "tok"
    data = post.call_args.kwargs["data"]
    assert data["code"] == "real"
    assert data["redirect_uri"] == f"http://127.0.0.1:{port}/callback"
    assert finish() == [404, 400, 400, 400, 400, 200]


@pytest.mark.slow  # real callback server
def test_grok_sign_in_from_the_command_line(port):
    from click.testing import CliRunner

    from gptme.cli.auth import main
    from gptme.llm import llm_grok_subscription as grok

    browser, _ = _browser(port, STRAY)
    post = _provider(access_token="tok", refresh_token="r")
    with (
        patch.object(grok, "OAUTH_CALLBACK_PORT", port),
        patch.object(grok, "_load_grok_cli_tokens", return_value=None),
        patch.object(grok, "_save_tokens") as save,
        patch("gptme.cli.auth._should_open_browser", return_value=True),
        patch("webbrowser.open", browser),
        patch("requests.post", post),
    ):
        result = CliRunner().invoke(main, ["grok-subscription"])
    assert result.exit_code == 0, result.output
    data = post.call_args.kwargs["data"]
    assert data["code"] == "real"
    assert data["redirect_uri"] == f"http://127.0.0.1:{port}/callback"
    save.assert_called_once()


@pytest.mark.slow  # real callback server
def test_openrouter_sign_in(port):
    from gptme.llm import llm_openrouter_subscription as openrouter

    # OpenRouter sends no state with this flow, so a made-up code can't be told apart.
    browser, finish = _browser(port, [""])
    post = _provider(key="sk-or-v1-x")
    with (
        patch.object(openrouter, "OAUTH_CALLBACK_PORT", port),
        patch("requests.post", post),
    ):
        assert openrouter.oauth_get_api_key(20, on_url_ready=browser) == "sk-or-v1-x"
    assert post.call_args.kwargs["json"]["code"] == "real"
    assert finish()[:2] == [404, 400]


@pytest.mark.slow  # real callback server
def test_openrouter_sign_in_reports_a_refusal(port):
    from gptme.llm import llm_openrouter_subscription as openrouter

    browser, _ = _browser(
        port, ["error=access_denied&error_description=No+thanks"], approve=False
    )
    with (
        patch.object(openrouter, "OAUTH_CALLBACK_PORT", port),
        pytest.raises(RuntimeError, match="refused or cancelled$"),
    ):
        openrouter.oauth_get_api_key(20, on_url_ready=browser)


@pytest.mark.slow  # real callback server
def test_openrouter_account_sign_in(port):
    from gptme.oauth import openrouter

    browser, _ = _browser(port, ["", "code=other&state=old", "error=x&state=old"])
    post = _provider(key="sk-or-v1-x")
    with patch("requests.post", post):
        key = openrouter.authenticate(
            timeout=20, open_browser=browser, callback_port=port
        )
    assert key == "sk-or-v1-x"
    assert post.call_args.kwargs["json"]["code"] == "real"


@pytest.mark.slow  # real callback server
@pytest.mark.parametrize("extra", ["", "&code=other"])
def test_openrouter_account_reports_a_refusal_without_state(port, extra):
    from gptme.oauth import openrouter

    refusal = "error=access_denied&error_description=No+thanks" + extra
    browser, _ = _browser(port, [refusal], approve=False)
    with (
        patch("requests.post") as post,
        pytest.raises(openrouter.OAuthError, match="refused or cancelled$"),
    ):
        openrouter.authenticate(timeout=5, open_browser=browser, callback_port=port)
    post.assert_not_called()


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_gptme_device_sign_in_survives_a_server_hiccup(status):
    from gptme.llm.llm_gptme import device_flow_authenticate

    start = Mock(status_code=200)
    start.json.return_value = {
        "device_code": "d",
        "user_code": "U",
        "verification_uri": "https://example.com/device",
        "expires_in": 900,
        "interval": 5,
    }
    hiccup = Mock(status_code=status)
    hiccup.json.side_effect = requests.exceptions.JSONDecodeError("x", "", 0)
    done = Mock(status_code=200)
    done.json.return_value = {"access_token": "tok", "expires_in": 86400}
    with (
        patch("requests.post", side_effect=[start, hiccup, done]),
        patch("gptme.llm.llm_gptme.time.sleep") as sleep,
        patch("gptme.llm.llm_gptme._save_token") as save,
    ):
        assert device_flow_authenticate()["access_token"] == "tok"
    save.assert_called_once()
    waits = [call.args[0] for call in sleep.call_args_list]
    assert waits == ([5, 10] if status == 429 else [5, 5])


def test_gptme_device_sign_in_ends_on_a_refusal_sent_as_429():
    from gptme.llm.llm_gptme import device_flow_authenticate

    start = Mock(status_code=200)
    start.json.return_value = {
        "device_code": "d",
        "user_code": "U",
        "verification_uri": "https://example.com/device",
    }
    refusal = Mock(status_code=429)
    refusal.json.return_value = {"error": "access_denied"}
    with (
        patch("requests.post", side_effect=[start, refusal]),
        patch("gptme.llm.llm_gptme.time.sleep"),
        pytest.raises(RuntimeError, match="access_denied"),
    ):
        device_flow_authenticate()
