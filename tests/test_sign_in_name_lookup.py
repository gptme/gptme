"""No browser sign-in looks up the name of its own address before it starts."""

import socket
from unittest.mock import Mock

import pytest
from click.testing import CliRunner


class _Listening(Exception):
    """The flow has its server and would now wait for the browser."""


def _stop(*_args: object) -> None:
    raise _Listening


def _openai() -> None:
    from gptme.llm.llm_openai_subscription import oauth_authenticate

    oauth_authenticate(on_url_ready=lambda _url: False)


def _grok() -> None:
    from gptme.llm.llm_grok_subscription import oauth_authenticate

    oauth_authenticate(on_url_ready=lambda _url: False)


def _openrouter() -> None:
    from gptme.llm.llm_openrouter_subscription import oauth_get_api_key

    oauth_get_api_key(on_url_ready=_stop)


def _openrouter_setup() -> None:
    from gptme.oauth.openrouter import OAuthError, authenticate

    with pytest.raises(OAuthError, match="timed out"):
        authenticate(callback_port=0, timeout=0, open_browser=lambda _url: True)
    raise _Listening


def _grok_command() -> None:
    from gptme.cli.auth import main

    args = ["grok-subscription", "--no-browser"]
    CliRunner().invoke(main, args, catch_exceptions=False)


def _mcp() -> None:
    pytest.importorskip("mcp")
    from gptme.mcp.oauth import LoopbackReceiver

    LoopbackReceiver().close()
    raise _Listening


@pytest.mark.parametrize(
    "sign_in", [_openai, _grok, _openrouter, _openrouter_setup, _grok_command, _mcp]
)
def test_sign_in_looks_up_no_name(monkeypatch, sign_in):
    from gptme.llm import (
        llm_grok_subscription,
        llm_openai_subscription,
        llm_openrouter_subscription,
    )

    for module in (
        llm_grok_subscription,
        llm_openai_subscription,
        llm_openrouter_subscription,
    ):
        monkeypatch.setattr(module, "OAUTH_CALLBACK_PORT", 0)
    monkeypatch.setattr(llm_grok_subscription, "_load_grok_cli_tokens", lambda: None)
    # OpenAI and Grok show their link before they listen: stop where they wait.
    monkeypatch.setattr("http.server.HTTPServer.handle_request", _stop)
    lookup = Mock(side_effect=lambda name="": name)
    monkeypatch.setattr(socket, "getfqdn", lookup)

    with pytest.raises(_Listening):
        sign_in()
    lookup.assert_not_called()
