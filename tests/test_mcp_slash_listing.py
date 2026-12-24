"""Typed ``/mcp`` listings show their result without a model reply."""

from unittest.mock import MagicMock, patch

import pytest

from gptme.chat import _should_prompt_for_input
from gptme.commands import handle_cmd
from gptme.logmanager import Log
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.mcp import execute_mcp


@pytest.fixture(autouse=True)
def _mcp_tool():
    init_tools(["mcp"])
    with (
        patch("gptme.tools.mcp.list_loaded_servers", return_value="listing"),
        patch("gptme.tools.mcp.search_mcp_servers", return_value="listing"),
        patch("gptme.tools.mcp._get_local_server_info", return_value="listing"),
        patch("gptme.tools.mcp.load_mcp_server", return_value="loaded"),
    ):
        yield


def _type(command: str) -> tuple[list[Message], Log]:
    typed = Message("user", command)
    manager = MagicMock(log=Log([typed]), workspace=None)
    out = list(handle_cmd(command, manager, from_user=True))
    return out, Log([Message("assistant", "hi"), typed, *out])


@pytest.mark.parametrize("command", ["/mcp list", "/mcp info x", "/mcp search x"])
def test_listing_returns_to_the_prompt(command: str):
    out, log = _type(command)
    assert out[0].content == "listing"
    assert _should_prompt_for_input(log)


def test_bare_command_shows_usage():
    out, log = _type("/mcp")
    assert "load <server>" in out[0].content
    assert _should_prompt_for_input(log)


def test_load_still_gets_a_reply():
    _, log = _type("/mcp load x")
    assert not _should_prompt_for_input(log)


def test_listing_the_model_asked_for_continues():
    result = list(execute_mcp("list", None, None))
    assert not _should_prompt_for_input(
        Log([Message("user", "which servers?"), Message("assistant", "…"), *result])
    )


def test_next_prompt_after_a_listing_gets_a_reply():
    _, log = _type("/mcp list")
    assert not _should_prompt_for_input(log.append(Message("user", "load the first")))
