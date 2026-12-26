"""Tests for the unseen_overwrite hook."""

import os
import subprocess
from pathlib import Path

import pytest

from gptme.hooks.dirty_diff import inject_dirty_diff
from gptme.hooks.types import ToolExecutePreData
from gptme.hooks.unseen_overwrite import unseen_overwrite_hook
from gptme.logmanager import Log
from gptme.message import Message
from gptme.prompts.workspace import prompt_workspace_runtime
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
        Message("system", "Ran command: `cat test_pages.py`\n```\nimport x\n```"),
        Message("system", "Ran command: `cd . && sed -n '1,9p' ./test_pages.py | nl`"),
        Message("system", "Ran command:\n```bash\nls docs\nhead test_pages.py\n```\nx"),
        Message("user", "rewrite this", files=[Path("tests/test_pages.py")]),
    ],
)
def test_known_file_can_be_replaced(existing, earlier):
    assert denials([Message("user", "hello"), earlier, CALL]) == []


def test_examples_in_the_system_prompt_are_not_a_mention(existing):
    prompt = Message("system", "Example:\n> save test_pages.py")
    request = Message("user", "fix pages.py")
    assert denials([prompt, request, CALL])
    files = Message("system", "## Selected files\n\n- test_pages.py")
    assert denials([prompt, files, request, CALL]) == []


def git(*args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=a", "-c", "user.email=a@b.c", *args], check=True
    )


@pytest.mark.parametrize("state", ["untracked", "modified", "committed"])
def test_gptmes_own_list_of_changes_is_not_a_mention(existing, state, monkeypatch):
    """Without git's help an untracked file is gone for good."""
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git("init", "-q")
    if state != "untracked":
        git("add", "test_pages.py")
        git("commit", "-qm", "x")
    if state == "modified":
        existing.write_text("changed\n")
    (existing.parent / "other.py").write_text("1\n")
    start = [
        Message("system", "You are gptme"),
        *prompt_workspace_runtime(existing.parent),
        *(
            m
            for m in inject_dirty_diff(None, existing.parent, [])
            if isinstance(m, Message)
        ),
    ]
    listed = "\n".join(msg.content for msg in start)
    assert ("test_pages.py" in listed) == (state != "committed")
    assert "other.py" in listed

    request = Message("user", "add a page")
    assert denials([*start, request, CALL])
    named = Message("user", "rewrite test_pages.py")
    assert denials([*start, named, CALL]) == []
    ls = Message("system", "Ran command: `git status --short`\n?? test_pages.py")
    assert denials([*start, request, ls, CALL]) == []


def test_a_file_shown_next_to_the_git_status_is_known(existing):
    status = "## Git Status\n\n**Branch:** `x`\n\n```\n?? a.py\n```"
    shown = "## Selected files\n\n```test_pages.py\nx\n```"
    for content in (f"{shown}\n\n{status}", f"{status}\n\n{shown}"):
        start = [Message("system", "You are gptme"), Message("system", content)]
        assert denials([*start, Message("user", "go on"), CALL]) == []


def test_the_models_own_words_are_not_a_mention(existing):
    plan = Message("assistant", "I'll check it with a quick test_pages.py")
    result = Message("system", "Ran command: `ls docs`\nindex.md")
    assert denials([Message("user", "fix pages.py"), plan, result, CALL])


@pytest.mark.parametrize(
    "echo",
    [
        "Ran command: `git add pages.py test_pages.py`\nNo output",
        "Ran allowlisted command: `ls test_pages.py.bak`",
        "Ran command: `cat pages.py > tmp/test_pages.py`\nNo output",
        "Ran command:\n```bash\ncat <<'E' > tmp/test_pages.py\nhi\nE\n```\nNo output",
        "Ran command:\n```bash\nmkdir tmp\necho hi > tmp/test_pages.py\n```\nNo output",
        "Ran command: `cd tmp && echo hi > test_pages.py`\nNo output",
    ],
)
def test_the_commands_echo_is_not_a_mention(existing, echo):
    assert denials([Message("user", "fix pages.py"), Message("system", echo), CALL])


@pytest.mark.parametrize(
    "command",
    ["cat <<'E' > {}\nhi\nE", "echo hi >{}", "echo hi > './{}'", "echo hi > {abs}"],
)
def test_a_file_the_model_wrote_in_the_shell_is_known(existing, command):
    command = command.format("test_pages.py", abs=existing)
    echo = f"Ran command:\n```bash\n{command}\n```\nNo output"
    assert denials([Message("user", "fix it"), Message("system", echo), CALL]) == []


def test_appending_in_the_shell_does_not_make_a_file_known(existing):
    echo = Message("system", "Ran command: `echo hi >> test_pages.py`\nNo output")
    assert denials([Message("user", "fix it"), echo, CALL])


def test_save_after_another_tool_in_the_same_reply(existing):
    """The server appends the first tool's result before it runs the next one."""
    reply = Message("assistant", f"```shell\nls docs\n```\n{CALL.content}")
    result = Message("system", "Ran command: `ls docs`\nindex.md")
    assert denials([Message("user", "fix pages.py"), reply, result])


def test_second_save_in_the_same_reply_is_refused_too(existing):
    """The model has not read the first refusal when its second save runs."""
    reply = Message("assistant", f"{CALL.content}\n{CALL.content}")
    messages = [Message("user", "fix pages.py"), reply]
    (reason,) = denials(messages)
    messages.append(Message("system", f"Tool execution denied: {reason}"))
    assert denials(messages)
    assert denials([*messages, CALL]) == []


@pytest.mark.parametrize("paths", [("a/{}", "{}"), ("{}", "a/{}")])
def test_same_name_in_two_folders_in_the_same_reply(existing, paths):
    """The refusal of the first names the second, but was not read yet."""
    (existing.parent / "a").mkdir()
    (existing.parent / "a" / existing.name).write_text("also the user's\n")
    first, second = (path.format(existing.name) for path in paths)
    calls = "\n".join(f"```save {path}\nnew\n```" for path in (first, second))
    messages = [Message("user", "fix pages.py"), Message("assistant", calls)]
    (reason,) = denials(messages, first)
    messages.append(Message("system", f"Tool execution denied: {reason}"))
    assert denials(messages, second)


@pytest.mark.parametrize("saves", [1, 2])
def test_the_next_reply_goes_through_in_the_terminal(existing, saves):
    """The terminal passes the log from before the reply whose tools run now."""
    reply = Message("assistant", "\n".join([CALL.content] * saves))
    (reason,) = denials([Message("user", "fix pages.py")])
    refusal = Message("system", f"Tool execution denied: {reason}")
    messages = [Message("user", "fix pages.py"), reply, *[refusal] * saves]
    assert denials(messages) == []


def test_part_of_another_name_is_not_a_mention(existing):
    text = "see my_test_pages.py, test_pages.python and test_pages.py.bak"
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


@pytest.fixture
def only_this_hook():
    from gptme.hooks import clear_hooks, init_hooks
    from gptme.tools import clear_tools, init_tools

    clear_hooks()
    init_tools(["save"])
    init_hooks(allowlist=["unseen_overwrite"])
    yield
    clear_hooks()
    clear_tools()


def test_refused_call_does_not_touch_the_file(existing, only_this_hook):
    """Through ToolUse.execute, with the hook registered by name."""
    log = Log([Message("user", "fix pages.py"), CALL])
    results = list(ToolUse("save", ["test_pages.py"], "new").execute(log))
    assert "already exists" in results[-1].content
    assert existing.read_text() == "the user's tests\n"
