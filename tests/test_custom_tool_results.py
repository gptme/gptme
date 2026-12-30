"""What a custom tool may return, and what the model reads when it can't be used."""

from __future__ import annotations

import pytest

from gptme.hooks import HookType, clear_hooks
from gptme.mcp.server import _collect_tool_output
from gptme.message import Message
from gptme.tools.base import ToolSpec, ToolUse


@pytest.fixture(autouse=True)
def _reset_hooks():
    clear_hooks()
    yield
    clear_hooks()


@pytest.fixture(params=["call-1", None], ids=["native", "fenced"])
def run(request, monkeypatch):
    """Run a tool with this ``execute``, as a native call and as a fenced block."""

    def _run(execute) -> list[Message]:
        spec = ToolSpec(name="price", desc="for tests", execute=execute)
        monkeypatch.setattr("gptme.tools.get_tool", lambda name: spec)
        seen: list[Message] = []
        use = ToolUse("price", [], "", call_id=request.param)
        results = list(use.execute(on_result_message=seen.append))
        assert [m.content for m in seen] == [m.content for m in results]
        # The provider needs exactly one answer to the call.
        assert results[-1].call_id == request.param
        return results

    return _run


def _yields(*values):
    def execute(code, args, kwargs):
        yield from values

    return execute


def _raises(error):
    def execute(code, args, kwargs):
        raise error

    return execute


def test_returned_text_is_the_result(run):
    [result] = run(lambda code, args, kwargs: "42 EUR")
    assert (result.role, result.content) == ("system", "42 EUR")


def test_yielded_text_and_messages_can_be_mixed(run):
    results = run(_yields("one", Message("system", "two"), "three"))
    assert [r.content for r in results] == ["one", "two", "three"]


def test_empty_text_is_said_to_be_empty(run):
    for execute in (lambda code, args, kwargs: "", _yields(" \n")):
        [result] = run(execute)
        assert result.content == "(empty text)"


@pytest.mark.parametrize(
    "execute", [lambda code, args, kwargs: None, _yields()], ids=["none", "generator"]
)
def test_a_tool_without_a_result_says_that_it_ran(run, execute):
    """The model took a missing result for a skipped call and ran the tool again."""
    [result] = run(execute)
    assert result.content == "Tool 'price' ran and returned nothing."


def test_the_call_is_answered_when_the_note_cannot_be_streamed(monkeypatch):
    spec = ToolSpec(name="price", desc="for tests", execute=_yields())
    monkeypatch.setattr("gptme.tools.get_tool", lambda name: spec)

    def disconnected(message):
        raise RuntimeError("stream disconnected")

    use = ToolUse("price", [], "", call_id="call-1")
    [result] = use.execute(on_result_message=disconnected)
    assert result.call_id == "call-1"
    assert "stream disconnected" in result.content


def test_hooks_see_only_what_the_tool_returned(run, monkeypatch):
    seen = []

    def hook(hook_type, data):
        if hook_type == HookType.TOOL_EXECUTE_POST:
            seen.append(data.result_msgs)
        return []

    monkeypatch.setattr("gptme.hooks.trigger_hook", hook)
    run(_yields())
    run(_yields("42 EUR"))
    nothing, [text] = seen
    assert nothing == ()
    assert text.content == "42 EUR"


@pytest.mark.parametrize("wrong", [42, ["42 EUR"], {"price": 42}])
def test_other_values_say_what_to_return(run, wrong):
    kind = type(wrong).__name__
    for execute in (lambda code, args, kwargs: wrong, _yields(wrong)):
        [result] = run(execute)
        assert result.content == (
            "Error executing tool 'price': "
            f"a tool must return or yield text or a Message, not {kind}"
        )
        assert (result.metadata or {})["tool_status"] == "failed"


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (KeyError("lemon"), "KeyError: 'lemon'"),
        (AssertionError(), "AssertionError"),
        (ValueError("No price for lemon"), "No price for lemon"),
    ],
)
def test_errors_can_be_understood(run, error, text):
    [result] = run(_raises(error))
    assert result.content == f"Error executing tool 'price': {text}"


def test_mcp_server_collects_text():
    results = _yields("one", Message("system", "two"))(None, None, None)
    assert _collect_tool_output(results) == "one\ntwo"
