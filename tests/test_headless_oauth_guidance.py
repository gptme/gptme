"""Tests for headless/SSH OAuth guidance across OpenRouter, ChatGPT, and Grok."""

import socket
import webbrowser
from unittest.mock import patch

import pytest

from gptme.util.headless import headless_oauth_hint


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _set_ssh_headless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 12345 10.0.0.2 22")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("BROWSER", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GPTME_HEADLESS", raising=False)


def test_headless_oauth_hint_mentions_port_forward_and_api_key() -> None:
    hint = headless_oauth_hint(1458)
    assert "ssh -L 1458:localhost:1458" in hint
    # Cancelling only ends the sign-in: name the setup options that need no browser.
    assert "start setup again" in hint
    assert "gptme.ai (device sign-in)" in hint
    assert "provider API key" in hint


def test_openrouter_oauth_headless_prints_guidance_and_skips_browser(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gptme.llm import llm_openrouter_subscription as mod

    _set_ssh_headless(monkeypatch)
    port = _free_port()
    monkeypatch.setattr(mod, "OAUTH_CALLBACK_PORT", port)
    with (
        patch.object(webbrowser, "open") as mock_open,
        pytest.raises(RuntimeError, match="timed out"),
    ):
        mod.oauth_get_api_key(timeout=0.05)

    mock_open.assert_not_called()
    out = capsys.readouterr().out
    assert "https://openrouter.ai/auth?" in out
    assert f"ssh -L {port}:localhost:{port}" in out
    assert "API key" in out
    assert f"port {port}" in out


def test_openai_oauth_headless_prints_guidance_and_skips_browser(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gptme.llm import llm_openai_subscription as mod

    _set_ssh_headless(monkeypatch)
    port = _free_port()
    monkeypatch.setattr(mod, "OAUTH_CALLBACK_PORT", port)
    with (
        patch.object(mod.webbrowser, "open") as mock_open,
        pytest.raises(TimeoutError, match="timed out"),
    ):
        mod.oauth_authenticate(timeout=0.05)

    mock_open.assert_not_called()
    out = capsys.readouterr().out
    assert "https://auth.openai.com/oauth/authorize?" in out
    assert f"ssh -L {port}:localhost:{port}" in out
    assert "API key" in out
    assert f"port {port}" in out


def test_grok_oauth_headless_prints_guidance_and_skips_browser(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gptme.llm import llm_grok_subscription as mod

    _set_ssh_headless(monkeypatch)
    port = _free_port()
    monkeypatch.setattr(mod, "OAUTH_CALLBACK_PORT", port)
    monkeypatch.setattr(mod, "_load_grok_cli_tokens", lambda: None)
    with (
        patch.object(webbrowser, "open") as mock_open,
        pytest.raises(TimeoutError, match="timed out"),
    ):
        mod.oauth_authenticate(timeout=0.05)

    mock_open.assert_not_called()
    out = capsys.readouterr().out
    assert "https://auth.x.ai/oauth2/authorize?" in out
    assert f"ssh -L {port}:localhost:{port}" in out
    assert "API key" in out
    assert f"port {port}" in out
