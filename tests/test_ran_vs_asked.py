"""The notice that lists what ran before a headless run may end (gptme#6491)."""

from types import SimpleNamespace

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.base import set_tool_format
from gptme.tools.complete import (
    _TASK_COMPLETE_MSG,
    SessionCompleteException,
    complete_hook,
)
from gptme.util.ran_vs_asked import count_notices, ran_vs_asked_notice

RUN = Message("assistant", "```shell\npython check_viewer.py\n```")
SAVE = Message("assistant", "```save a.txt\nhello\n```")
COMPLETE = [
    Message("assistant", "Done.\n```complete\n```"),
    Message("system", _TASK_COMPLETE_MSG),
]


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    init_tools(allowlist=["complete", "save", "shell", "ipython"])
    for var in ("GPTME_PERSIST", "GPTME_VERIFY_COMPLETION"):
        monkeypatch.delenv(var, raising=False)
    _set_interactive(monkeypatch, False)


def _set_interactive(monkeypatch, interactive: bool) -> None:
    monkeypatch.setattr(
        "gptme.tools.complete._effective_chat",
        lambda manager: SimpleNamespace(interactive=interactive),
    )


def _log(tmp_path, *messages: Message) -> LogManager:
    return LogManager(
        [Message("user", "Rehearse viewer.py"), *messages],
        logdir=tmp_path / "conv",
        lock=False,
    )


def _complete(manager: LogManager) -> list:
    return list(complete_hook(list(manager.log.messages), manager=manager))


def test_first_complete_lists_the_commands_and_the_second_ends(tmp_path):
    manager = _log(tmp_path, RUN, *COMPLETE)
    (notice,) = _complete(manager)
    assert "- shell: python check_viewer.py" in notice.content
    assert count_notices(manager.log.messages) == 1

    for m in COMPLETE:
        manager.append(m.replace(timestamp=notice.timestamp))
    with pytest.raises(SessionCompleteException):
        _complete(manager)


def test_retry_of_the_same_complete_does_not_end_or_repeat(tmp_path):
    manager = _log(tmp_path, RUN, *COMPLETE)
    before = list(manager.log.messages)
    _complete(manager)
    # A retry rebuilt from the log already shows the notice.
    assert _complete(manager) == []
    # A snapshot without it gets the saved notice again.
    assert len(list(complete_hook(before, manager=manager))) == 1
    assert count_notices(manager.log.messages) == 1


def test_a_new_request_gets_its_own_notice(tmp_path):
    manager = _log(tmp_path, RUN, *COMPLETE)
    _complete(manager)
    manager.append(Message("user", "Now run it again"))
    for m in (RUN, *COMPLETE):
        manager.append(Message(m.role, m.content))
    assert len(_complete(manager)) == 1


def test_no_notice_when_nothing_ran(tmp_path):
    with pytest.raises(SessionCompleteException):
        _complete(_log(tmp_path, SAVE, *COMPLETE))


def test_no_notice_when_a_person_is_present(tmp_path, monkeypatch):
    _set_interactive(monkeypatch, True)
    with pytest.raises(SessionCompleteException):
        _complete(_log(tmp_path, RUN, *COMPLETE))


def test_held_back_complete_is_not_a_verification_attempt(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_VERIFY_COMPLETION", "false")
    monkeypatch.setenv("GPTME_VERIFY_COMPLETION_MAX_RETRIES", "1")
    manager = _log(tmp_path, RUN, *COMPLETE)
    (notice,) = _complete(manager)
    for m in COMPLETE:
        manager.append(m.replace(timestamp=notice.timestamp))
    # The one allowed retry is still there: verification fails without ending.
    assert any("verification failed" in m.content for m in _complete(manager))


def test_native_tool_calls_are_listed():
    set_tool_format("tool")
    try:
        call = '@shell(call_1): {"command": "python check_viewer.py"}'
        code = '@ipython(call_2): {"code": "import viewer"}'
        notice = ran_vs_asked_notice(
            [Message("assistant", call), Message("assistant", code)]
        )
    finally:
        set_tool_format("markdown")
    assert notice is not None
    assert "- shell: python check_viewer.py\n- ipython: import viewer" in notice.content


def test_long_lists_keep_the_last_commands():
    notice = ran_vs_asked_notice(
        [Message("assistant", f"```shell\necho {i}\n```") for i in range(20)]
    )
    assert notice is not None
    assert "- ... 5 earlier\n- shell: echo 5\n" in notice.content
    assert "echo 19" in notice.content
