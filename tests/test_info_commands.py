"""Information-only slash commands return to the prompt without a model call."""

import sys
from unittest.mock import patch

import pytest

from gptme.chat import _run_chat_loop, _should_prompt_for_input
from gptme.logmanager import Log, LogManager
from gptme.message import Message
from gptme.tools import init_tools


def _model_calls(tmp_path, *commands: str) -> tuple[int, list[Message]]:
    """Type ``commands`` after a finished turn, then exit; count model turns."""
    chat = sys.modules["gptme.chat"]
    # /pre-commit is only registered where a runner is installed; the tests
    # that reach it mock the run itself.
    with patch("gptme.tools.precommit.get_precommit_runner", return_value="pre-commit"):
        init_tools(["shell", "mcp", "lessons", "autocompact", "precommit"])
    manager = LogManager(
        [Message("user", "hello"), Message("assistant", "hi")],
        logdir=tmp_path / "conversation",
        lock=False,
    )
    calls = 0

    def process(manager, *args, **kwargs):
        nonlocal calls
        calls += 1
        manager.append(Message("assistant", "unrequested reply"))

    typed = iter([Message("user", command) for command in commands])

    def get_input(log, *args, **kwargs):
        # Same contract as _get_user_input: None with an unanswered log
        # means "generate now", None at the prompt means the user left.
        return next(typed, None) if _should_prompt_for_input(log) else None

    with (
        patch.object(chat, "_process_message_conversation", side_effect=process),
        patch.object(chat, "_get_user_input", side_effect=get_input),
        patch.object(chat, "trigger_hook", return_value=[]),
    ):
        _run_chat_loop(manager, [], stream=False)
    return calls, manager.log.messages


@pytest.mark.parametrize(
    "command",
    [
        "/skills",
        "/skills list",
        "/lesson",
        "/lesson list",
        "/mcp list",
        "/mcp info",
        "/compact trim",
        "/compact nonsense",
    ],
)
def test_info_command_makes_no_model_call(tmp_path, command):
    calls, messages = _model_calls(tmp_path, command)
    assert calls == 0
    # The output stays in the log, so the next prompt can refer to it.
    assert messages[-1].role == "system"
    # A resumed conversation decides from the saved log.
    assert _should_prompt_for_input(Log(messages))
    # The next real prompt is answered.
    assert not _should_prompt_for_input(Log([*messages, Message("user", "next")]))


def test_shell_command_output_still_goes_to_the_model(tmp_path):
    calls, messages = _model_calls(tmp_path, "/shell echo marker")
    assert calls == 1
    assert any("marker" in m.content for m in messages if m.role == "system")


@pytest.mark.parametrize(
    ("result", "expected"),
    [((True, None), 0), ((False, None), 0), ((False, "ruff failed"), 1)],
)
def test_precommit_only_asks_the_model_about_failures(tmp_path, result, expected):
    with patch("gptme.tools.precommit.run_precommit_checks", return_value=result):
        calls, _ = _model_calls(tmp_path, "/pre-commit")
    assert calls == expected


def test_later_command_still_goes_to_the_model(tmp_path):
    """/pre-commit removes its own line, so only the last message may decide."""
    with patch(
        "gptme.tools.precommit.run_precommit_checks",
        return_value=(False, "ruff failed"),
    ):
        calls, _ = _model_calls(tmp_path, "/skills list", "/pre-commit")
    assert calls == 1


def test_marker_survives_save_and_load(tmp_path):
    _, messages = _model_calls(tmp_path, "/skills list")
    manager = LogManager(messages, logdir=tmp_path / "saved", lock=False)
    manager.write()
    loaded = LogManager.load(tmp_path / "saved", lock=False)
    assert _should_prompt_for_input(loaded.log)
