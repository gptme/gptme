"""Tests for the `gptme-auth login` device flow."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests
from click.testing import CliRunner

from gptme.cli.auth import main

AUTHORIZE = {
    "device_code": "dev123",
    "user_code": "ABCD-1234",
    "verification_uri": "https://example.test/device",
    "expires_in": 900,
    "interval": 5,
}


def _resp(status: int = 200, body: dict | list | None = None) -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.json.return_value = body if body is not None else {}
    r.raise_for_status.return_value = None
    return r


def _login(posts: list, args: list[str] | None = None):
    """Run `login` with the given sequence of requests.post results/exceptions."""
    runner = CliRunner()
    with (
        patch("requests.post", side_effect=posts) as post,
        patch("gptme.cli.auth.time.sleep") as sleep,
        patch("gptme.cli.auth.webbrowser.open"),
        patch("gptme.llm.llm_gptme._save_token") as save,
    ):
        result = runner.invoke(
            main,
            ["login", "--url", "https://svc.test", "--no-browser"] + (args or []),
        )
    return result, post, sleep, save


def test_login_success_saves_token():
    result, _, _, save = _login(
        [
            _resp(200, AUTHORIZE),
            _resp(200, {"access_token": "tok", "sub": "me"}),
        ]
    )
    assert result.exit_code == 0, result.output
    assert "Authorization successful" in result.output
    save.assert_called_once()


def test_pending_then_success():
    result, _, sleep, save = _login(
        [
            _resp(200, AUTHORIZE),
            _resp(400, {"error": "authorization_pending"}),
            _resp(200, {"access_token": "tok"}),
        ]
    )
    assert result.exit_code == 0, result.output
    assert sleep.call_count == 2
    save.assert_called_once()


def test_slow_down_bumps_interval():
    result, _, sleep, _ = _login(
        [
            _resp(200, AUTHORIZE),
            _resp(400, {"error": "slow_down"}),
            _resp(200, {"access_token": "tok"}),
        ]
    )
    assert result.exit_code == 0, result.output
    assert [c.args[0] for c in sleep.call_args_list] == [5, 10]


@pytest.mark.parametrize(
    ("error", "message"),
    [("access_denied", "denied"), ("expired_token", "expired")],
)
def test_terminal_poll_errors_exit_nonzero(error, message):
    result, _, _, save = _login([_resp(200, AUTHORIZE), _resp(400, {"error": error})])
    assert result.exit_code == 1
    assert message in result.output
    save.assert_not_called()


@pytest.mark.parametrize(
    "exc", [requests.exceptions.ConnectionError, requests.exceptions.Timeout]
)
def test_transient_poll_error_is_retried(exc):
    result, post, _, save = _login(
        [
            _resp(200, AUTHORIZE),
            exc("blip"),
            _resp(200, {"access_token": "tok"}),
        ]
    )
    assert result.exit_code == 0, result.output
    assert post.call_count == 3
    save.assert_called_once()


@pytest.mark.parametrize(
    ("body", "wait"),
    [
        ({"error": "slow_down", "interval": 60}, 60),
        ({"error": "rate_limited"}, 10),
        (["busy"], 10),
    ],
)
def test_rate_limit_waits_as_long_as_the_server_asks(body, wait):
    result, _, sleep, _ = _login(
        [_resp(200, AUTHORIZE), _resp(429, body), _resp(200, {"access_token": "tok"})]
    )
    assert result.exit_code == 0, result.output
    assert [c.args[0] for c in sleep.call_args_list] == [5, wait]


def test_answer_that_is_not_an_object_ends_the_login_cleanly():
    result, _, _, _ = _login([_resp(200, AUTHORIZE), _resp(400, ["busy"])])
    assert result.exit_code == 1
    assert "Unexpected server response (HTTP 400)" in result.output


def test_rate_limit_status_with_a_refusal_ends_the_login():
    result, _, _, save = _login(
        [_resp(200, AUTHORIZE), _resp(429, {"error": "access_denied"})]
    )
    assert result.exit_code == 1
    assert "denied" in result.output
    save.assert_not_called()


def test_rate_limit_without_json_does_not_end_the_login():
    result, post, _, save = _login(
        [_resp(200, AUTHORIZE), _resp(429), _resp(200, {"access_token": "tok"})]
    )
    assert result.exit_code == 0, result.output
    assert post.call_count == 3
    save.assert_called_once()


@pytest.mark.parametrize("status", [500, 502, 503])
def test_server_error_does_not_end_the_login(status):
    result, post, _, save = _login(
        [
            _resp(status),
            _resp(200, AUTHORIZE),
            _resp(status, {"error": "internal"}),
            _resp(200, {"access_token": "tok"}),
        ]
    )
    assert result.exit_code == 0, result.output
    assert post.call_count == 4
    save.assert_called_once()


def test_authorize_gives_up_on_a_lasting_server_error():
    bad = _resp(503)
    bad.raise_for_status.side_effect = requests.exceptions.HTTPError(response=bad)
    result, post, _, _ = _login([bad, bad, bad])
    assert result.exit_code == 1
    assert "Authorization request failed: 503" in result.output
    assert post.call_count == 3


def test_authorize_timeout_exits_cleanly():
    result, _, _, _ = _login([requests.exceptions.Timeout("slow")])
    assert result.exit_code == 1
    assert "Timed out" in result.output
    assert not isinstance(result.exception, requests.exceptions.Timeout)


def test_schemeless_auth_url_exits_cleanly():
    """A --auth-url without a scheme is a bad argument, not a crash (#7731)."""
    result, _, _, _ = _login(
        [requests.exceptions.MissingSchema("no scheme")],
        args=["--auth-url", "example.com"],
    )
    assert result.exit_code == 1
    assert not isinstance(result.exception, requests.exceptions.MissingSchema)
    assert "example.com" in result.output
    assert "Check your --auth-url argument" in result.output


def test_persistent_network_error_stops_at_deadline_and_reports_cause():
    """Repeated transient failures end at the device-code deadline, nonzero, with the cause."""
    clock = {"t": 0.0}

    def fake_sleep(seconds):
        clock["t"] += seconds

    # Replace the module's `time`, not `time.sleep` itself: that one is shared, so a
    # thread another test left behind would move this clock too.
    fake_time = SimpleNamespace(sleep=fake_sleep, monotonic=lambda: clock["t"])
    posts = [_resp(200, AUTHORIZE)] + [
        requests.exceptions.ConnectionError("net down")
    ] * 500
    runner = CliRunner()
    with (
        patch("requests.post", side_effect=posts) as post,
        patch("gptme.cli.auth.time", fake_time),
        patch("gptme.cli.auth.webbrowser.open"),
        patch("gptme.llm.llm_gptme._save_token") as save,
    ):
        result = runner.invoke(
            main, ["login", "--url", "https://svc.test", "--no-browser"]
        )
    assert result.exit_code == 1
    assert "Timed out" in result.output
    assert "net down" in result.output
    # 900s deadline / 5s interval = 180 polls (+1 authorize call)
    assert post.call_count == 181
    save.assert_not_called()


@pytest.mark.parametrize("no_browser", [False, True])
def test_openrouter_prints_url_before_browser_launch(no_browser: bool) -> None:
    """The sign-in URL stays usable when automatic browser selection fails."""
    import io

    from rich.console import Console

    url = "https://openrouter.ai/auth?callback_url=test&code_challenge=test"
    output = io.StringIO()

    def authenticate(*, on_url_ready):
        should_open = on_url_ready(url)
        assert url in output.getvalue()
        assert should_open is (not no_browser)
        return "sk-or-test-cli"

    with (
        patch("gptme.cli.auth.console", Console(file=output, width=200)),
        patch("gptme.cli.auth._is_headless", return_value=False),
        patch(
            "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
            side_effect=authenticate,
        ),
        patch("gptme.config.set_config_value") as save,
    ):
        result = CliRunner().invoke(
            main, ["openrouter"] + (["--no-browser"] if no_browser else [])
        )
    assert result.exit_code == 0, (result.output, result.exception)
    save.assert_called_once_with(
        "env.OPENROUTER_API_KEY", "sk-or-test-cli", local=True, reload=False
    )


@pytest.mark.parametrize("main_config", ["[env\n", '[hooks]\nscripts = "invalid"\n'])
def test_openrouter_saves_key_without_reloading_broken_main_config(
    isolate_user_config: Path, main_config: str
) -> None:
    """A broken main config must not turn a successful local write into failure."""
    import tomllib

    isolate_user_config.write_text(main_config, encoding="utf-8")
    with patch(
        "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
        return_value="sk-or-v1-minted-key",
    ):
        result = CliRunner().invoke(main, ["openrouter", "--no-browser"])
    saved = tomllib.loads(
        isolate_user_config.with_name("config.local.toml").read_text(encoding="utf-8")
    )
    assert saved["env"]["OPENROUTER_API_KEY"] == "sk-or-v1-minted-key"
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Authentication successful" in result.output
    assert "created but not saved" not in result.output
    assert "OPENROUTER_API_KEY=sk-or-v1-minted-key" not in result.output
    assert isolate_user_config.read_text(encoding="utf-8") == main_config


@pytest.fixture
def stdout_isatty(monkeypatch: pytest.MonkeyPatch):
    """Make the CliRunner's captured stdout report a terminal (or not)."""
    import click.testing

    def set_tty(value: bool) -> None:
        monkeypatch.setattr(
            click.testing._NamedTextIOWrapper, "isatty", lambda self: value
        )

    return set_tty


@pytest.mark.parametrize(
    "error", [PermissionError("read-only"), ValueError("bad toml")]
)
def test_openrouter_config_write_failure_keeps_minted_key(
    error: Exception, stdout_isatty
) -> None:
    """If saving fails at a terminal, the freshly minted key is printed, not lost."""
    stdout_isatty(True)
    with (
        patch("gptme.cli.auth._is_headless", return_value=False),
        patch(
            "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
            return_value="sk-or-v1-minted-key",
        ),
        patch("gptme.config.set_config_value", side_effect=error),
    ):
        result = CliRunner().invoke(main, ["openrouter"])
    assert result.exit_code == 1
    assert "OPENROUTER_API_KEY=sk-or-v1-minted-key" in result.output
    assert str(error) in result.output
    assert "Authentication successful" not in result.output


def test_openrouter_config_write_failure_does_not_wrap_key_on_narrow_terminal(
    stdout_isatty, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real-length key stays on one line at 80 columns so it can be copied whole."""
    stdout_isatty(True)
    monkeypatch.setenv("COLUMNS", "80")
    key = "sk-or-v1-" + "0123456789abcdef" * 4  # real keys: prefix + 64 hex chars
    with (
        patch("gptme.cli.auth._is_headless", return_value=False),
        patch(
            "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
            return_value=key,
        ),
        patch("gptme.config.set_config_value", side_effect=PermissionError("ro")),
    ):
        result = CliRunner().invoke(main, ["openrouter"])
    assert result.exit_code == 1
    assert f"OPENROUTER_API_KEY={key}\n" in result.output


def test_openrouter_config_write_failure_does_not_print_key_off_terminal(
    stdout_isatty,
) -> None:
    """Off a terminal (agent shell tool, file, pipe) the key must not be printed."""
    stdout_isatty(False)
    with (
        patch("gptme.cli.auth._is_headless", return_value=False),
        patch(
            "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
            return_value="sk-or-v1-minted-key",
        ),
        patch("gptme.config.set_config_value", side_effect=PermissionError("ro")),
    ):
        result = CliRunner().invoke(main, ["openrouter"])
    assert result.exit_code == 1
    assert "sk-or-v1-minted-key" not in result.output
    assert "not saved" in result.output
    assert "https://openrouter.ai/settings/keys" in result.output


@pytest.mark.parametrize(
    ("env", "platform", "expected"),
    [
        ({"SSH_CONNECTION": "1.2.3.4 5 6.7.8.9 22"}, "darwin", True),
        ({"SSH_CONNECTION": "1.2.3.4 5 6.7.8.9 22"}, "linux", True),
        # ssh -X: a forwarded display can reach the remote callback
        (
            {"SSH_CONNECTION": "1.2.3.4 5 6.7.8.9 22", "DISPLAY": "localhost:10.0"},
            "linux",
            False,
        ),
        # VS Code Remote-SSH sets BROWSER to a helper that opens URLs locally
        (
            {"SSH_CONNECTION": "1.2.3.4 5 6.7.8.9 22", "BROWSER": "/x/browser.sh"},
            "linux",
            False,
        ),
        ({"CI": "true", "DISPLAY": ":0"}, "linux", True),
        ({}, "linux", True),
        ({"DISPLAY": ":0"}, "linux", False),
        ({"WAYLAND_DISPLAY": "wayland-0"}, "linux", False),
        ({}, "darwin", False),
    ],
)
def test_is_headless(monkeypatch, env, platform, expected) -> None:
    """SSH without a display and display-less Linux must not launch a (terminal) browser."""
    import sys

    from gptme.cli import auth

    for var in (
        "SSH_CONNECTION",
        "SSH_CLIENT",
        "SSH_TTY",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "BROWSER",
        "CI",
        "GPTME_HEADLESS",
    ):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(sys, "platform", platform)
    assert auth._is_headless() is expected


@pytest.mark.parametrize(
    ("headless", "no_browser", "opens"),
    # Headless without --no-browser defaults to device-code login (tested below).
    [(False, False, True), (False, True, False), (True, True, False)],
)
def test_openai_subscription_browser_choice(headless, no_browser, opens) -> None:
    """With --no-browser the URL is printed with a port-forward hint, not opened."""
    import io

    from rich.console import Console

    output = io.StringIO()
    seen: dict = {}
    auth_result = MagicMock(account_id="acct-1234567890abcdefghij")

    def authenticate(*, on_url_ready, read_callback_url=None):
        seen["open"] = on_url_ready("https://auth.openai.com/oauth/authorize?x=1")
        return auth_result

    with (
        patch("gptme.cli.auth.console", Console(file=output, width=200)),
        patch("gptme.cli.auth._is_headless", return_value=headless),
        patch(
            "gptme.llm.llm_openai_subscription.oauth_authenticate",
            side_effect=authenticate,
        ),
    ):
        result = CliRunner().invoke(
            main, ["openai-subscription"] + (["--no-browser"] if no_browser else [])
        )
    assert result.exit_code == 0, (result.output, result.exception)
    assert seen["open"] is opens
    assert ("ssh -L 1455:localhost:1455" in output.getvalue()) is (not opens)


def test_device_login_skips_browser_when_headless() -> None:
    """The device flow prints its URL and code; it must not launch lynx over SSH."""
    token = {"access_token": "tok", "token_type": "bearer"}
    with (
        patch("gptme.cli.auth._is_headless", return_value=True),
        patch(
            "requests.post",
            side_effect=[_resp(200, AUTHORIZE), _resp(200, token)],
        ),
        patch("gptme.cli.auth.time.sleep"),
        patch("gptme.cli.auth.webbrowser.open") as opened,
        patch("gptme.llm.llm_gptme._save_token"),
    ):
        result = CliRunner().invoke(main, ["login", "--url", "https://svc.test"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert str(AUTHORIZE["user_code"]) in result.output
    opened.assert_not_called()


def test_openrouter_headless_prints_port_forward_hint() -> None:
    """Over SSH the OpenRouter flow explains how to reach its localhost callback."""
    import io

    from rich.console import Console

    from gptme.llm.llm_openrouter_subscription import OAUTH_CALLBACK_PORT

    output = io.StringIO()
    seen: dict = {}

    def authenticate(*, on_url_ready):
        seen["open"] = on_url_ready("https://openrouter.ai/auth?x=1")
        return "sk-or-test-cli"

    with (
        patch("gptme.cli.auth.console", Console(file=output, width=200)),
        patch("gptme.cli.auth._is_headless", return_value=True),
        patch(
            "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
            side_effect=authenticate,
        ),
        patch("gptme.config.set_config_value"),
    ):
        result = CliRunner().invoke(main, ["openrouter"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert seen["open"] is False
    hint = f"ssh -L {OAUTH_CALLBACK_PORT}:localhost:{OAUTH_CALLBACK_PORT}"
    assert hint in output.getvalue()


# --- openai-subscription -------------------------------------------------------

OPENAI_ACCESS_TOKEN = (
    # header.{"sub": "user-123", "exp": 4102444800}.sig
    "eyJhbGciOiJub25lIn0."
    + __import__("base64")
    .urlsafe_b64encode(b'{"sub": "user-123", "exp": 4102444800}')
    .decode()
    .rstrip("=")
    + ".sig"
)


def _openai_device_server(token_poll_statuses: list[int], usercode_status: int = 200):
    """Fake auth.openai.com for the Codex-style device code flow.

    Returns (side_effect, calls) for patching ``requests.post``.
    """
    from gptme.llm import llm_openai_subscription as sub

    calls: list[tuple[str, dict]] = []
    polls = iter(token_poll_statuses)

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url == sub.DEVICE_AUTH_USERCODE_URL:
            return _resp(
                usercode_status,
                {
                    "device_auth_id": "device-auth-123",
                    "user_code": "CODE-12345",
                    "interval": "5",
                },
            )
        if url == sub.DEVICE_AUTH_TOKEN_URL:
            status = next(polls)
            if status == 200:
                return _resp(
                    200,
                    {
                        "authorization_code": "poll-code-321",
                        "code_challenge": "code-challenge-321",
                        "code_verifier": "code-verifier-321",
                    },
                )
            return _resp(status)
        if url == sub.OAUTH_TOKEN_URL:
            return _resp(
                200,
                {"access_token": OPENAI_ACCESS_TOKEN, "refresh_token": "refresh-123"},
            )
        raise AssertionError(f"unexpected POST {url}")

    return post, calls


def _openai_login(args: list[str], post, *, headless: bool = False):
    runner = CliRunner()
    with (
        patch("gptme.llm.llm_openai_subscription.requests.post", side_effect=post),
        patch("gptme.cli.auth.time.sleep") as sleep,
        patch("gptme.cli.auth._is_headless", return_value=headless),
        patch("gptme.cli.auth.webbrowser.open") as browser,
        patch("gptme.llm.llm_openai_subscription._save_tokens") as save,
    ):
        result = runner.invoke(main, ["openai-subscription", *args])
    return result, sleep, browser, save


def test_openai_device_auth_matches_codex_flow():
    """Request shapes follow codex-rs/login/src/device_code_auth.rs."""
    from gptme.llm import llm_openai_subscription as sub

    post, calls = _openai_device_server([404, 403, 200])
    result, sleep, browser, save = _openai_login([], post, headless=True)
    assert result.exit_code == 0, (result.output, result.exception)
    assert "https://auth.openai.com/codex/device" in result.output
    assert "CODE-12345" in result.output
    assert "Authentication successful" in result.output
    browser.assert_not_called()
    assert [c.args[0] for c in sleep.call_args_list] == [5, 5, 5]

    urls = [url for url, _ in calls]
    assert urls == [
        "https://auth.openai.com/api/accounts/deviceauth/usercode",
        "https://auth.openai.com/api/accounts/deviceauth/token",
        "https://auth.openai.com/api/accounts/deviceauth/token",
        "https://auth.openai.com/api/accounts/deviceauth/token",
        "https://auth.openai.com/oauth/token",
    ]
    assert calls[0][1]["json"] == {"client_id": sub.OAUTH_CLIENT_ID}
    assert calls[1][1]["json"] == {
        "device_auth_id": "device-auth-123",
        "user_code": "CODE-12345",
    }
    assert calls[-1][1]["data"] == {
        "client_id": "app_EMoamEEZ73f0CkXaXp7hrann",
        "grant_type": "authorization_code",
        "code": "poll-code-321",
        "redirect_uri": "https://auth.openai.com/deviceauth/callback",
        "code_verifier": "code-verifier-321",
    }

    save.assert_called_once()
    saved = save.call_args.args[0]
    assert saved.access_token == OPENAI_ACCESS_TOKEN
    assert saved.refresh_token == "refresh-123"
    assert saved.account_id == "user-123"
    assert saved.expires_at == 4102444800


@pytest.mark.parametrize(
    ("status", "reason"),
    [(404, "not enabled"), (403, "status 403"), (429, "status 429"), (503, "503")],
)
def test_openai_device_auth_without_a_code_falls_back_to_browser_login(status, reason):
    post, _ = _openai_device_server([], usercode_status=status)
    with patch("gptme.cli.auth._openai_subscription_browser_login") as browser_login:
        browser_login.return_value.account_id = "acct"
        result, _, _, save = _openai_login([], post, headless=True)
    assert result.exit_code == 0, (result.output, result.exception)
    assert reason in result.output
    browser_login.assert_called_once_with(False)
    save.assert_not_called()


def test_openai_device_auth_unexpected_poll_status_fails():
    post, _ = _openai_device_server([404, 400])
    result, _, _, save = _openai_login([], post, headless=True)
    assert result.exit_code == 1
    assert "status 400" in result.output
    save.assert_not_called()


@pytest.mark.parametrize("status", [429, 503])
def test_openai_device_auth_keeps_polling_through_server_errors(status):
    post, _ = _openai_device_server([status, 200])
    result, _, _, save = _openai_login([], post, headless=True)
    assert result.exit_code == 0, result.output
    save.assert_called_once()


def test_openai_device_auth_retries_network_blips():
    post, _ = _openai_device_server([200])
    attempts = {"n": 0}

    def flaky(url, **kwargs):
        from gptme.llm import llm_openai_subscription as sub

        if url == sub.DEVICE_AUTH_TOKEN_URL and attempts["n"] == 0:
            attempts["n"] += 1
            raise requests.exceptions.ConnectionError("blip")
        return post(url, **kwargs)

    result, _, _, save = _openai_login([], flaky, headless=True)
    assert result.exit_code == 0, result.output
    save.assert_called_once()


def test_openai_subscription_headless_defaults_to_device_auth():
    with (
        patch("gptme.cli.auth._is_headless", return_value=True),
        patch("gptme.cli.auth._openai_subscription_device_login") as device,
        patch("gptme.cli.auth._openai_subscription_browser_login") as browser_login,
    ):
        device.return_value.account_id = "acct"
        result = CliRunner().invoke(main, ["openai-subscription"])
    assert result.exit_code == 0, result.output
    assert "No display detected" in result.output
    device.assert_called_once_with(False)
    browser_login.assert_not_called()


@pytest.mark.parametrize(
    ("args", "headless", "should_open"),
    [
        ([], False, True),  # desktop behaviour unchanged
        (["--no-browser"], False, False),
        (["--no-browser"], True, False),  # explicit localhost flow on headless
    ],
)
def test_openai_subscription_browser_flow(args, headless, should_open):
    seen = {}

    def authenticate(*, on_url_ready, read_callback_url):
        seen["open"] = on_url_ready("https://auth.openai.com/oauth/authorize?x=1")
        seen["paste"] = read_callback_url
        auth = MagicMock()
        auth.account_id = "acct"
        return auth

    with (
        patch("gptme.cli.auth._is_headless", return_value=headless),
        patch(
            "gptme.llm.llm_openai_subscription.oauth_authenticate",
            side_effect=authenticate,
        ),
        patch("gptme.cli.auth._openai_subscription_device_login") as device,
    ):
        result = CliRunner().invoke(main, ["openai-subscription", *args])
    assert result.exit_code == 0, (result.output, result.exception)
    device.assert_not_called()
    assert seen["open"] is should_open
    # CliRunner stdin is not a TTY, so the paste fallback stays off here
    assert seen["paste"] is None


@pytest.mark.skipif(__import__("os").name != "posix", reason="select() on pipes")
def test_fd_line_reader_returns_lines_times_out_and_hits_eof():
    import os

    from gptme.cli.auth import _fd_line_reader

    r, w = os.pipe()
    try:
        read_line = _fd_line_reader(r, poll_interval=0.01)
        assert read_line() == ""  # nothing typed yet: return instead of blocking
        os.write(w, b"first\nhttp://localhost:1455/auth/callback?code=c")
        assert read_line() == "first"
        assert read_line() == ""  # partial line is kept until newline
        os.write(w, b"&state=s\n")
        assert read_line() == "http://localhost:1455/auth/callback?code=c&state=s"
        os.close(w)
        w = -1
        with pytest.raises(EOFError):
            read_line()
    finally:
        os.close(r)
        if w != -1:
            os.close(w)


def test_login_escapes_rich_markup_in_poll_error() -> None:
    """Server error strings containing Rich closing tags must not raise MarkupError."""
    result, _, _, save = _login(
        [_resp(200, AUTHORIZE), _resp(400, {"error": "bad [/foo] error"})]
    )
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "bad [/foo] error" in result.output
    save.assert_not_called()


def test_login_escapes_rich_markup_in_url_and_device_fields() -> None:
    """URLs and device-flow fields containing brackets must render literally."""
    auth_payload = {
        **AUTHORIZE,
        "user_code": "CODE-[/bar]",
        "verification_uri": "https://example.test/[/baz]",
    }
    runner = CliRunner()
    with (
        patch(
            "requests.post",
            side_effect=[
                _resp(200, auth_payload),
                _resp(200, {"access_token": "tok", "sub": "user[/qux]"}),
            ],
        ),
        patch("gptme.cli.auth.time.sleep"),
        patch("gptme.cli.auth.webbrowser.open"),
        patch("gptme.llm.llm_gptme._save_token"),
    ):
        result = runner.invoke(
            main,
            ["login", "--url", "https://svc.test/[/foo]", "--no-browser"],
        )
    assert result.exit_code == 0, (result.output, result.exception)
    assert "https://svc.test/[/foo]" in result.output
    assert "CODE-[/bar]" in result.output
    assert "user[/qux]" in result.output


def test_openrouter_escapes_rich_markup_in_error() -> None:
    """OpenRouter OAuth errors with Rich markup tags must exit cleanly."""
    with patch(
        "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
        side_effect=RuntimeError("server said [/foo]"),
    ):
        result = CliRunner().invoke(main, ["openrouter", "--no-browser"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "server said [/foo]" in result.output


def test_openai_subscription_escapes_rich_markup_in_error() -> None:
    """OpenAI subscription errors with Rich markup tags must exit cleanly."""
    with patch(
        "gptme.llm.llm_openai_subscription.oauth_authenticate",
        side_effect=RuntimeError("server said [/foo]"),
    ):
        result = CliRunner().invoke(main, ["openai-subscription", "--no-browser"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "server said [/foo]" in result.output


def test_device_code_prompt_escapes_rich_markup() -> None:
    """A code or URL with Rich tags must print as typed, not raise MarkupError."""
    import io

    from rich.console import Console

    from gptme.cli.auth import _print_device_code_prompt

    output = io.StringIO()
    with patch("gptme.cli.auth.console", Console(file=output, width=200)):
        _print_device_code_prompt("https://x.test/[/foo]", "AB[/bar]", 900)
        _print_device_code_prompt(
            "https://x.test/[/foo]", "AB[/bar]", 900, "https://x.test/[/baz]"
        )
    text = output.getvalue()
    assert "AB[/bar]" in text
    assert "https://x.test/[/foo]" in text
    assert "https://x.test/[/baz]" in text


def test_device_poll_waits_when_server_sends_zero():
    """Neither a zero interval nor a zero back-off may remove the wait."""
    from gptme.cli import auth

    outcomes = iter([None, auth._SlowDown(0), "token"])
    with patch("gptme.cli.auth.time.sleep") as sleep:
        result = auth._poll_device_authorization(
            lambda: next(outcomes), interval=0, expires_in=60
        )

    assert result == "token"
    assert [call.args[0] for call in sleep.call_args_list] == [1, 1, 1]
