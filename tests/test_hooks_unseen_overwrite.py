"""Tests for the unseen_overwrite hook."""

from pathlib import Path

import pytest

from gptme.hooks.types import ToolExecutePreData
from gptme.hooks.unseen_overwrite import unseen_overwrite_hook
from gptme.logmanager import Log
from gptme.message import Message
from gptme.tools import ToolUse

CALL = Message("assistant", "```save test_pages.py\nnew\n```")


def denials(messages, path="test_pages.py", tool="save") -> list[str]:
    data = ToolExecutePreData(
        log=Log(messages), tool_use=ToolUse(tool, [str(path)], "new")
    )
    assert list(unseen_overwrite_hook(data)) == []
    return data.denials


@pytest.fixture
def existing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "test_pages.py"
    path.write_text("the user's tests\n")
    return path


def test_first_save_is_refused_and_the_second_goes_through(existing):
    messages = [Message("user", "fix pages.py"), CALL]
    (reason,) = denials(messages)
    assert "test_pages.py already exists" in reason
    messages += [Message("system", f"Tool execution denied: {reason}"), CALL]
    assert denials(messages) == []


@pytest.mark.parametrize(
    "earlier",
    [
        Message("user", "rewrite test_pages.py"),
        Message("system", "Ran command: `ls`\npages.py\ntest_pages.py\n"),
        Message("system", "Saved to ./test_pages.py"),
        Message("user", "rewrite this", files=[Path("tests/test_pages.py")]),
    ],
)
def test_known_file_can_be_replaced(existing, earlier):
    assert denials([earlier, Message("user", "go on"), CALL]) == []


def test_part_of_another_name_is_not_a_mention(existing):
    text = "see my_test_pages.py and test_pages.python"
    assert denials([Message("user", text), CALL])


def test_absolute_path_and_keyword_arguments(existing):
    log = Log([Message("user", "fix it"), CALL])
    use = ToolUse("save", None, None, {"path": str(existing), "content": "new"})
    data = ToolExecutePreData(log=log, tool_use=use)
    list(unseen_overwrite_hook(data))
    assert data.denied


def test_new_empty_and_other_tools_are_left_alone(existing, tmp_path):
    (tmp_path / "empty.py").touch()
    messages = [Message("user", "fix it"), CALL]
    assert denials(messages, "new.py") == []
    assert denials(messages, "empty.py") == []
    assert denials(messages, tmp_path) == []
    assert denials(messages, tool="append") == []


def test_without_a_conversation_nothing_is_refused(existing):
    data = ToolExecutePreData(tool_use=ToolUse("save", ["test_pages.py"], "new"))
    list(unseen_overwrite_hook(data))
    assert not data.denied


def test_refused_call_does_not_touch_the_file(existing):
    """Through ToolUse.execute, with the hook as registered by default."""
    from gptme.hooks import init_hooks
    from gptme.tools import init_tools

    init_tools(["save"])
    init_hooks()
    log = Log([Message("user", "fix pages.py"), CALL])
    results = list(ToolUse("save", ["test_pages.py"], "new").execute(log))
    assert "already exists" in results[-1].content
    assert existing.read_text() == "the user's tests\n"
