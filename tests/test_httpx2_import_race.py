"""``settle_httpx2_import`` keeps httpx2 imported before the OpenAI SDK runs.

openai 2.x read ``sys.modules["httpx2"]`` without waiting for an in-flight
import. openai 3 imports httpx2 at the top of ``openai._httpx2``, so the SDK
itself now blocks on the import lock and the partial-module read cannot be
reproduced. The settle call stays as a cheap guard; these tests cover its
contract and that every entry point calls it first.
"""

import sys

import pytest


@pytest.mark.parametrize("installed", [True, False])
def test_settle_httpx2_optional_dependency(monkeypatch, installed: bool) -> None:
    """Settling imports the dependency when present and tolerates its absence."""
    from types import ModuleType
    from unittest.mock import patch

    from gptme.llm.llm_openai import settle_httpx2_import

    # None makes Python raise ModuleNotFoundError even in all-extras installs.
    monkeypatch.setitem(
        sys.modules, "httpx2", ModuleType("httpx2") if installed else None
    )
    with patch("builtins.__import__", wraps=__import__) as imports:
        settle_httpx2_import()
    assert [call.args[0] for call in imports.call_args_list] == ["httpx2"]


def test_openai_entry_points_settle_httpx2_first(monkeypatch) -> None:
    from unittest.mock import Mock

    import openai

    from gptme.llm import llm_openai, recovery
    from gptme.llm.request_limits import bounded_client

    settle = Mock()
    monkeypatch.setattr(llm_openai, "settle_httpx2_import", settle)

    def construct_after_settle(**kwargs: object) -> Mock:
        settle.assert_called_once_with()
        return Mock()

    monkeypatch.setattr(openai, "OpenAI", construct_after_settle)
    llm_openai._LazyClient("OpenAI", {"api_key": "sk-test"})._materialize()
    settle.assert_called_once_with()
    settle.reset_mock()

    monkeypatch.setattr(recovery, "recovery_active", lambda: True)
    monkeypatch.setattr(recovery, "recovery_remaining_seconds", lambda: None)
    monkeypatch.setattr(openai, "DefaultHttpxClient", construct_after_settle)
    client = Mock()
    client._client.follow_redirects = True
    with bounded_client(client, "openai"):
        pass
    settle.assert_called_once_with()
