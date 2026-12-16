"""Tests for /btw: an ephemeral side question that is never saved.

The LLM is always mocked; no provider request is made.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.commands.base import execute_cmd
from gptme.llm.models import get_model
from gptme.logmanager import LogManager
from gptme.message import Message


@pytest.fixture()
def manager(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "conv"
    logdir.mkdir()
    # LogManager.workspace resolves this symlink.
    (logdir / "workspace").symlink_to(workspace)
    mgr = LogManager(
        log=[
            Message("system", "You are a helpful assistant."),
            Message("user", "We are refactoring parser.py to use a state machine."),
            Message("assistant", "Sounds good. I'll start with the tokenizer."),
        ],
        logdir=logdir,
        lock=False,
    )
    mgr.write()
    return mgr


def _run_btw(manager: LogManager, content: str) -> bool:
    """Mirror the chat loop: append the user's input, then dispatch it."""
    msg = Message("user", content)
    manager.append(msg)
    return execute_cmd(msg, manager, from_user=True)


def _patched(answer: str):
    model = get_model("openai/gpt-4o")
    return (
        patch("gptme.llm.models.get_default_model", return_value=model),
        patch("gptme.llm.reply", return_value=Message("assistant", answer)),
    )


def test_btw_leaves_log_and_saved_file_unchanged(manager: LogManager):
    before_len = len(manager.log.messages)
    before_file = manager.logfile.read_bytes()

    p_model, p_reply = _patched("It is a finite-state machine.")
    with p_model, p_reply as mock_reply:
        assert _run_btw(manager, "/btw what pattern are we using?")

    mock_reply.assert_called_once()
    assert len(manager.log.messages) == before_len
    assert manager.logfile.read_bytes() == before_file
    contents = [m.content for m in manager.log.messages]
    assert not any("what pattern" in c for c in contents)
    assert not any("finite-state" in c for c in contents)


def test_btw_sends_prior_conversation_plus_question(manager: LogManager):
    p_model, p_reply = _patched("A state machine.")
    with p_model, p_reply as mock_reply:
        _run_btw(manager, "/btw which file are we editing?")

    mock_reply.assert_called_once()
    sent: list[Message] = mock_reply.call_args.args[0]
    joined = "\n".join(m.content for m in sent)
    assert "refactoring parser.py" in joined
    assert "start with the tokenizer" in joined
    # The question is the final user turn, and the /btw command itself is not
    # sent as a regular turn.
    assert sent[-1].role == "user"
    assert "which file are we editing?" in sent[-1].content
    assert not any(m.content.startswith("/btw") for m in sent)
    # No tool schemas are offered for the side call.
    assert mock_reply.call_args.kwargs.get("tools") is None


def test_btw_never_executes_tools(manager: LogManager):
    target = manager.workspace / "pwned.txt"
    answer = f"Sure, let me check.\n\n```shell\ntouch {target}\n```\n"

    p_model, p_reply = _patched(answer)
    with (
        p_model,
        p_reply as mock_reply,
        patch("gptme.tools.ToolUse.execute") as mock_execute,
        patch("gptme.tools.execute_msg") as mock_execute_msg,
    ):
        _run_btw(manager, "/btw can you list the files?")

    mock_reply.assert_called_once()
    mock_execute.assert_not_called()
    mock_execute_msg.assert_not_called()
    assert not target.exists()
    assert not any("touch" in m.content for m in manager.log.messages)


@pytest.mark.parametrize("content", ["/btw", "/btw   "])
def test_btw_empty_prints_usage(
    manager: LogManager, content: str, capsys: pytest.CaptureFixture[str]
):
    before_len = len(manager.log.messages)
    p_model, p_reply = _patched("unused")
    with p_model, p_reply as mock_reply:
        assert _run_btw(manager, content)

    mock_reply.assert_not_called()
    assert "Usage: /btw <question>" in capsys.readouterr().out
    assert len(manager.log.messages) == before_len


def test_btw_streams_through_real_reply_without_saving(
    manager: LogManager, capsys: pytest.CaptureFixture[str]
):
    """Run the real reply() path with only the provider stream faked."""
    from gptme.llm import _StreamWithMetadata

    target = manager.workspace / "pwned.txt"
    chunks = ["It is a ", "state machine.\n\n", f"```shell\ntouch {target}\n```\n"]
    calls: list[dict] = []

    def fake_stream(messages, model, tools, **kwargs):
        calls.append({"messages": messages, "tools": tools})

        def gen():
            yield from chunks
            return {"model": model}

        return _StreamWithMetadata(gen(), model)

    before_len = len(manager.log.messages)
    before_file = manager.logfile.read_bytes()
    with (
        patch(
            "gptme.llm.models.get_default_model",
            return_value=get_model("openai/gpt-4o"),
        ),
        patch("gptme.llm.init_llm"),
        patch("gptme.llm._stream", side_effect=fake_stream),
        patch("gptme.tools.ToolUse.execute") as mock_execute,
    ):
        assert _run_btw(manager, "/btw what pattern are we using?")

    assert len(calls) == 1
    assert calls[0]["tools"] is None
    assert "what pattern are we using?" in calls[0]["messages"][-1].content
    assert "state machine" in capsys.readouterr().out
    mock_execute.assert_not_called()
    assert not target.exists()
    assert len(manager.log.messages) == before_len
    assert manager.logfile.read_bytes() == before_file
