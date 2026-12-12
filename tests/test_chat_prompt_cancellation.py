"""Cover the different meanings of Ctrl-C and EOF at the chat prompt."""

import importlib
from pathlib import Path

import pytest

from gptme.chat import _get_user_input
from gptme.logmanager import Log, LogManager
from gptme.message import Message
from gptme.util.interrupt import _interruptible_var


@pytest.mark.parametrize("use_manager", [False, True], ids=["plain", "idle-wake"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError], ids=["ctrl-c", "eof"])
def test_prompt_user_distinguishes_interrupt_from_eof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_manager: bool,
    error: type[BaseException],
) -> None:
    def interrupted_prompt() -> str:
        raise error

    chat = importlib.import_module("gptme.chat")
    monkeypatch.setattr(chat, "prompt_user", interrupted_prompt)
    messages = [Message("assistant", "Ready")]
    manager = (
        LogManager.load(tmp_path, initial_msgs=messages, create=True)
        if use_manager
        else None
    )
    log = manager.log if manager is not None else Log(messages=messages)

    result = _get_user_input(log, None, manager=manager)

    if error is EOFError:
        assert result is None
    else:
        assert result is not None, "Ctrl-C should re-prompt rather than exit"
        assert isinstance(result, chat.PromptCancelled)


def test_prompt_eof_during_path_inclusion_clears_interruptible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def eof_during_path_inclusion(
        _message: Message, _workspace: Path | None
    ) -> Message:
        assert _interruptible_var.get() is True
        raise EOFError

    chat = importlib.import_module("gptme.chat")
    monkeypatch.setattr(chat, "prompt_user", lambda: "read @file.txt")
    monkeypatch.setattr(chat, "include_paths", eof_during_path_inclusion)

    assert _get_user_input(Log(messages=[Message("assistant", "Ready")]), None) is None
    assert _interruptible_var.get() is False
