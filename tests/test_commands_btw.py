"""Tests for /btw: an ephemeral side question that is never saved.

The LLM is always mocked; no provider request is made.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.commands.base import execute_cmd
from gptme.commands.llm import _answer_without_thinking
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


@pytest.fixture()
def restore_output_format():
    from gptme.message import get_output_format, set_output_format

    prev = get_output_format()
    yield set_output_format
    set_output_format(prev)


def _run_real_reply(manager: LogManager, answer: str) -> None:
    """Run /btw through the real reply() path, faking only the provider stream."""
    from gptme.llm import _StreamWithMetadata

    def fake_stream(messages, model, tools, **kwargs):
        def gen():
            yield answer
            return {"model": model}

        return _StreamWithMetadata(gen(), model)

    with (
        patch(
            "gptme.llm.models.get_default_model",
            return_value=get_model("openai/gpt-4o"),
        ),
        patch("gptme.llm.init_llm"),
        patch("gptme.llm._stream", side_effect=fake_stream),
    ):
        assert _run_btw(manager, "/btw what pattern are we using?")


def test_btw_shows_answer_in_quiet_mode_without_saving(
    manager: LogManager,
    capsys: pytest.CaptureFixture[str],
    restore_output_format,
):
    """The TUI runs in quiet mode and captures stdout during commands."""
    restore_output_format("quiet")
    before_len = len(manager.log.messages)
    before_file = manager.logfile.read_bytes()

    _run_real_reply(manager, "It is a state machine.")

    assert "It is a state machine." in capsys.readouterr().out
    assert len(manager.log.messages) == before_len
    assert manager.logfile.read_bytes() == before_file


def test_btw_shows_answer_in_json_mode_without_saving(
    manager: LogManager,
    capsys: pytest.CaptureFixture[str],
    restore_output_format,
):
    """The command wrapper makes one event; the answer must not be a nested event."""
    import json

    restore_output_format("json")
    before_len = len(manager.log.messages)

    _run_real_reply(manager, "It is a state machine.")

    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # The only assistant event is the wrapper's, carrying the plain answer text.
    assert [e["content"] for e in events if e["role"] == "assistant"] == [
        "It is a state machine."
    ]
    assert len(manager.log.messages) == before_len


@pytest.mark.parametrize("fmt", ["quiet", "json"])
def test_btw_hides_thinking_block_and_signature(
    manager: LogManager,
    capsys: pytest.CaptureFixture[str],
    restore_output_format,
    fmt: str,
):
    """Exact shape the Anthropic adapter streams for a reasoning model."""
    from gptme.llm.llm_anthropic import _thinking_footer

    thinking = "Hmm, the log says parser.py."
    footer = _thinking_footer("c2lnbmF0dXJl" * 20, thinking)
    streamed = f"<think>\n{thinking}\n{footer}\n</think>\n\nIt is a state machine."
    restore_output_format(fmt)

    _run_real_reply(manager, streamed)

    out = capsys.readouterr().out
    assert "It is a state machine." in out
    assert "think-sig" not in out
    assert "<think>" not in out
    assert thinking not in out


@pytest.mark.parametrize("fmt", ["quiet", "json"])
def test_btw_hides_reasoning_that_contains_closing_tag(
    manager: LogManager,
    capsys: pytest.CaptureFixture[str],
    restore_output_format,
    fmt: str,
):
    """Reasoning may quote </think>; the framed block still ends at its footer."""
    from gptme.llm.llm_anthropic import _thinking_footer

    thinking = "The parser closes blocks at </think> and then continues."
    footer = _thinking_footer("c2lnbmF0dXJl" * 20, thinking)
    streamed = f"<think>\n{thinking}\n{footer}\n</think>\n\nIt is a state machine."
    restore_output_format(fmt)

    _run_real_reply(manager, streamed)

    out = capsys.readouterr().out
    assert "It is a state machine." in out
    assert "think-sig" not in out
    assert "and then continues" not in out


@pytest.mark.parametrize("fmt", ["quiet", "json"])
def test_btw_keeps_literal_think_tags_in_answer(
    manager: LogManager,
    capsys: pytest.CaptureFixture[str],
    restore_output_format,
    fmt: str,
):
    """An answer explaining the tag syntax is not reasoning and must survive."""
    streamed = "Wrap it like <think>reasoning</think> and put the answer after."
    restore_output_format(fmt)

    _run_real_reply(manager, streamed)

    assert streamed in capsys.readouterr().out


@pytest.mark.parametrize("fmt", ["quiet", "json"])
def test_btw_keeps_leading_literal_think_tags_in_answer(
    manager: LogManager,
    capsys: pytest.CaptureFixture[str],
    restore_output_format,
    fmt: str,
):
    """A literal tag example that *starts* the answer is not unsigned reasoning."""
    streamed = "<think>reasoning</think> goes first, then the answer."
    restore_output_format(fmt)

    _run_real_reply(manager, streamed)

    assert streamed in capsys.readouterr().out


@pytest.mark.parametrize("fmt", ["quiet", "json"])
def test_btw_hides_unsigned_adapter_reasoning(
    manager: LogManager,
    capsys: pytest.CaptureFixture[str],
    restore_output_format,
    fmt: str,
):
    """OpenAI/DeepSeek stream ``<think>\\n...\\n</think>`` without a signature."""
    streamed = (
        "<think>\nHmm, the log says parser.py.\n</think>\n\nIt is a state machine."
    )
    restore_output_format(fmt)

    _run_real_reply(manager, streamed)

    out = capsys.readouterr().out
    assert "It is a state machine." in out
    assert "<think>" not in out
    assert "Hmm, the log says parser.py." not in out


def test_answer_without_thinking_leading_literal_think_tag():
    streamed = "<think>reasoning</think> goes first, then the answer."
    assert _answer_without_thinking(streamed) == streamed


def test_answer_without_thinking_hides_unfinished_reasoning_quoting_closer():
    """A quoted </think> in cut-off reasoning is not a real closer."""
    streamed = "<think>\nThe user asks about </think> tags, so I should"
    assert _answer_without_thinking(streamed) == ""


@pytest.mark.parametrize("fmt", ["quiet", "json"])
def test_btw_hides_redacted_and_unfinished_reasoning(
    manager: LogManager,
    capsys: pytest.CaptureFixture[str],
    restore_output_format,
    fmt: str,
):
    restore_output_format(fmt)
    _run_real_reply(
        manager, "<think redacted>\nopaque\n</think redacted>\n\nVisible answer."
    )
    out = capsys.readouterr().out
    assert "Visible answer." in out
    assert "opaque" not in out

    # Cut off by max_tokens mid-reasoning: nothing of it is shown.
    _run_real_reply(manager, "<think>\nstill reasoning when the budget ran out")
    assert "still reasoning" not in capsys.readouterr().out

    # Quoted closer in unfinished reasoning is not a real block end.
    _run_real_reply(manager, "<think>\nThe user asks about </think> tags, so I should")
    assert "The user asks about" not in capsys.readouterr().out


def test_btw_disables_anthropic_native_web_search(
    manager: LogManager, monkeypatch: pytest.MonkeyPatch
):
    """The Anthropic adapter adds web search from an env var even with tools=None.

    Runs the adapter's real payload builder inside /btw's reply() call, and
    checks the process environment is never touched.
    """
    import os

    from gptme.llm.llm_anthropic import _prepare_messages_for_api

    monkeypatch.setenv("GPTME_ANTHROPIC_WEB_SEARCH", "true")
    env_before = dict(os.environ)
    seen: list[list | None] = []

    def fake_reply(msgs, *args, **kwargs):
        assert dict(os.environ) == env_before
        seen.append(_prepare_messages_for_api(msgs, None)[2])
        return Message("assistant", "ok")

    model = get_model("openai/gpt-4o")
    with (
        patch("gptme.llm.models.get_default_model", return_value=model),
        patch("gptme.llm.reply", side_effect=fake_reply),
    ):
        assert _run_btw(manager, "/btw what pattern are we using?")

    assert seen == [None]
    # Outside /btw the same call still offers native search.
    after = _prepare_messages_for_api(
        [Message("system", "sys"), Message("user", "hi")], None
    )[2]
    assert after is not None and after[0]["name"] == "web_search"
