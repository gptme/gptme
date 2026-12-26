"""Tests for the `gptme-auth login` device flow."""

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


def _resp(status: int = 200, body: dict | None = None) -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.json.return_value = body if body is not None else {}
    r.raise_for_status.return_value = None
    return r


def _login(posts: list):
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
            ["login", "--url", "https://svc.test", "--no-browser"],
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


def test_authorize_timeout_exits_cleanly():
    result, _, _, _ = _login([requests.exceptions.Timeout("slow")])
    assert result.exit_code == 1
    assert "Timed out" in result.output
    assert not isinstance(result.exception, requests.exceptions.Timeout)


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
    save.assert_called_once_with("env.OPENROUTER_API_KEY", "sk-or-test-cli", local=True)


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
    [(False, False, True), (False, True, False), (True, False, False)],
)
def test_openai_subscription_browser_choice(headless, no_browser, opens) -> None:
    """Over SSH the URL is printed with a port-forward hint instead of opening lynx."""
    import io

    from rich.console import Console

    output = io.StringIO()
    seen: dict = {}
    auth_result = MagicMock(account_id="acct-1234567890abcdefghij")

    def authenticate(*, on_url_ready):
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
