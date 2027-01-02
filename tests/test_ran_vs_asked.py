"""The notice that lists what ran before a headless run may end (gptme#6491)."""

from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.base import ToolFormat, set_tool_format
from gptme.tools.complete import (
    _TASK_COMPLETE_MSG,
    SessionCompleteException,
    complete_hook,
)
from gptme.util.ran_vs_asked import (
    _NOTICE_OPEN,
    count_notices,
    ran_vs_asked_notice,
    steps_taken,
)

RUN = Message("assistant", "```shell\npython check_viewer.py\n```")
SAVE = Message("assistant", "```save a.txt\nhello\n```")
COMPLETE = [
    Message("assistant", "Done.\n```complete\n```"),
    Message("system", _TASK_COMPLETE_MSG),
]


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    init_tools(allowlist=["complete", "save", "shell", "ipython"])
    for var in (
        "GPTME_PERSIST",
        "GPTME_VERIFY_COMPLETION",
        "GPTME_MAX_STEPS",
        "GPTME_SUBAGENT_AGENT_ID",
    ):
        monkeypatch.delenv(var, raising=False)
    _set_interactive(monkeypatch, False)
    # Another test's chat loop may have left its count in this context.
    token = steps_taken.set(None)
    yield
    steps_taken.reset(token)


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


def test_a_tool_that_prints_the_notice_does_not_hide_it(tmp_path):
    """`cat` on this module, in the same reply as `complete`, prints the words."""
    printed = Message("system", f"Ran command: `cat x`\n\n{_NOTICE_OPEN}")
    manager = _log(tmp_path, RUN, COMPLETE[0], printed, COMPLETE[1])
    (notice,) = _complete(manager)
    assert "- shell: python check_viewer.py" in notice.content


def test_a_retry_shows_the_notice_again_if_only_a_tool_printed_it(tmp_path):
    printed = Message("system", f"Ran command: `cat x`\n\n```\n{_NOTICE_OPEN}\n```")
    manager = _log(tmp_path, RUN, COMPLETE[0], printed, COMPLETE[1])
    before = list(manager.log.messages)
    _complete(manager)
    # Prepared without the saved notice: the tool output must not stand in for it.
    (notice,) = complete_hook(before, manager=manager)
    assert isinstance(notice, Message)
    assert "- shell: python check_viewer.py" in notice.content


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


def test_notice_source_is_not_test_output(tmp_path: Path) -> None:
    from gptme.util.unrun_results import correction_after_step

    source = Message("assistant", '```ipython\nlabel = "10 tests passed"\n```')
    manager = _log(tmp_path, source, Message("system", ""), *COMPLETE)
    (notice,) = _complete(manager)
    assert "10 tests passed" in notice.content
    manager.append(Message("assistant", "All tests pass.\n```complete\n```"))
    correction = correction_after_step(manager.log.messages)
    assert correction is not None
    assert "no tool call in this conversation ran a test" in correction.content


@pytest.mark.slow
def test_notice_source_does_not_consume_a_verification_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_VERIFY_COMPLETION", "false")
    monkeypatch.setenv("GPTME_VERIFY_COMPLETION_MAX_RETRIES", "1")
    source = Message("assistant", f'```ipython\nlabel = "{_TASK_COMPLETE_MSG}"\n```')
    manager = _log(tmp_path, source, Message("system", ""), *COMPLETE)
    _complete(manager)
    for message in COMPLETE:
        manager.append(message)
    assert any(
        "verification failed" in message.content for message in _complete(manager)
    )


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


@pytest.mark.parametrize("written_format", ["markdown", "xml", "tool"])
@pytest.mark.parametrize("resumed_format", ["markdown", "xml", "tool"])
def test_notice_uses_the_recorded_format_after_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    written_format: ToolFormat,
    resumed_format: ToolFormat,
) -> None:
    """Execute in one format, then inspect that history after changing format."""
    from gptme.logmanager import Log
    from gptme.tools import execute_msg, get_tool
    from gptme.tools.base import ToolSpec

    executed: list[str] = []

    def execute(
        code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
    ) -> Generator[Message, None, None]:
        executed.append(code or (kwargs or {}).get("command", ""))
        yield Message("system", "checked helper only")

    fake = ToolSpec(name="shell", desc="test", execute=execute)
    monkeypatch.setattr(
        "gptme.tools.get_tool", lambda name: fake if name == "shell" else get_tool(name)
    )
    calls = {
        "markdown": "```shell\npython check_viewer.py\n```",
        "xml": "<tool-use><shell>python check_viewer.py</shell></tool-use>",
        "tool": '@shell(call_1): {"command": "python check_viewer.py"}',
    }
    # This other-format example must not be reinterpreted as a second command.
    example = (
        "```shell\npython viewer.py\n```"
        if written_format == "xml"
        else "<tool-use><shell>python viewer.py</shell></tool-use>"
    )
    set_tool_format(written_format)
    try:
        reply = Message(
            "assistant",
            calls[written_format] + "\n\nExample only:\n" + example,
            metadata={"tool_format": written_format},
        )
        results = list(execute_msg(reply))
        assert executed == ["python check_viewer.py"]
        # Read the saved log in the new format, as on resume.
        path = tmp_path / "conversation.jsonl"
        Log([reply, *results]).write_jsonl(path)
        set_tool_format(resumed_format)
        history = Log.read_jsonl(path).messages
        notice = ran_vs_asked_notice(history)
        assert notice is not None
        assert "- shell: python check_viewer.py" in notice.content
        assert "python viewer.py" not in notice.content
    finally:
        set_tool_format("markdown")


def test_long_lists_keep_the_first_and_last_commands():
    notice = ran_vs_asked_notice(
        [Message("assistant", f"```shell\necho {i}\n```") for i in range(20)]
    )
    assert notice is not None
    assert "echo 4\n- ... 5 more, not shown\n- shell: echo 10\n" in notice.content
    assert "- shell: echo 0\n" in notice.content
    assert "echo 19" in notice.content


@pytest.mark.parametrize(
    ("limit", "given"), [("2", False), ("3", False), ("4", True), ("x", True)]
)
def test_no_notice_when_it_would_hit_the_step_limit(
    monkeypatch, tmp_path, limit: str, given: bool
):
    """A finished run must not become a step-limit stop."""
    monkeypatch.setenv("GPTME_MAX_STEPS", limit)
    manager = _log(tmp_path, RUN, *COMPLETE)
    if given:
        assert len(_complete(manager)) == 1
    else:
        with pytest.raises(SessionCompleteException):
            _complete(manager)


@pytest.mark.parametrize("limit", ["4", "10"])
def test_a_resumed_request_has_its_own_step_budget(
    monkeypatch, tmp_path, limit: str
) -> None:
    """Replies saved by an earlier run don't count towards GPTME_MAX_STEPS."""
    import importlib

    chat = importlib.import_module("gptme.chat")  # gptme.chat is also a function
    monkeypatch.setenv("GPTME_MAX_STEPS", limit)
    manager = _log(tmp_path, *[RUN, Message("system", "ok")] * 10)
    replies = ["Done.\n```complete\n```", "Checked.\n```complete\n```"]
    seen = []

    def step(log, *args, **kwargs):
        # The same hook call and order as the real step(): hook, then the reply.
        seen.extend(_complete(manager))
        yield Message("assistant", replies.pop(0))
        yield Message("system", _TASK_COMPLETE_MSG)

    monkeypatch.setattr(chat, "step", step)
    with pytest.raises(SessionCompleteException):
        chat._process_message_conversation(manager, False, "markdown", None)
    assert len(seen) == 1
    assert count_notices(list(manager.log.messages)) == 1


@pytest.mark.parametrize(
    ("tool_format", "content"),
    [
        ("tool", '@ipython(call_1): {"code": "import viewer; viewer.main()"}'),
        ("xml", "<tool-use>\n<ipython>\nimport viewer\n</ipython>\n</tool-use>"),
    ],
)
def test_a_call_to_an_unavailable_tool_is_not_reported_as_run(
    monkeypatch, tool_format: ToolFormat, content: str
) -> None:
    from gptme.tools import execute_msg, get_tool

    monkeypatch.setattr(
        "gptme.tools.get_tool",
        lambda name: None if name == "ipython" else get_tool(name),
    )
    set_tool_format(tool_format)
    try:
        call = Message("assistant", content, metadata={"tool_format": tool_format})
        assert ran_vs_asked_notice([call, *execute_msg(call)]) is None
    finally:
        set_tool_format("markdown")


@pytest.mark.parametrize(
    ("tool_format", "content"),
    [
        (
            "tool",
            '@shell(call_1): {"command": "sleep 60"}\n'
            '@shell(call_2): {"command": "python viewer.py"}',
        ),
        ("markdown", "```shell\nsleep 60\n```\n```shell\npython viewer.py\n```"),
    ],
)
def test_a_call_after_ctrl_c_is_not_reported_as_run(
    monkeypatch, tool_format: ToolFormat, content: str
) -> None:
    from gptme.tools import execute_msg
    from gptme.tools.base import ToolUse

    def interrupted(self, **kwargs):
        raise KeyboardInterrupt
        yield

    monkeypatch.setattr(ToolUse, "execute", interrupted)
    set_tool_format(tool_format)
    try:
        call = Message("assistant", content)
        notice = ran_vs_asked_notice([call, *execute_msg(call)])
    finally:
        set_tool_format("markdown")
    assert notice is not None
    assert "sleep 60" in notice.content
    assert "python viewer.py" not in notice.content


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("tool", ["shell", "ipython", "tmux"])
def test_denied_calls_are_not_reported_as_run(native, tool, monkeypatch, tmp_path):
    """Use execute_msg's actual denial results, including per-message indices."""
    from gptme.hooks import HookType
    from gptme.tools import execute_msg, get_tool
    from gptme.tools.base import ToolSpec

    executed = []

    def execute(code, args, kwargs):
        executed.append(code or (kwargs or {}).get("command"))
        yield Message("system", "checked helper only")

    def hooks(hook_type, data, **kwargs):
        if (
            hook_type == HookType.TOOL_EXECUTE_PRE
            and data.tool_use.content == "python viewer.py"
        ):
            data.deny("not approved")
        if (
            hook_type == HookType.TOOL_EXECUTE_PRE
            and (data.tool_use.kwargs or {}).get("command") == "python viewer.py"
        ):
            data.deny("not approved")
        return []

    monkeypatch.setattr("gptme.hooks.trigger_hook", hooks)
    fake = ToolSpec(name=tool, desc="test", execute=execute)
    # Only the tool under test: `complete` must stay `complete`.
    monkeypatch.setattr(
        "gptme.tools.get_tool",
        lambda name: fake if name == tool else get_tool(name),
    )
    set_tool_format("tool" if native else "markdown")
    try:

        def calls(*commands):
            if native:
                import json

                return Message(
                    "assistant",
                    "\n".join(
                        f"@{tool}(call-{i}): {json.dumps({'command': command})}"
                        for i, command in enumerate(commands)
                    ),
                )
            return Message(
                "assistant",
                "\n".join(f"```{tool}\n{command}\n```" for command in commands),
            )

        attempted = calls("python viewer.py", "python check_viewer.py")
        results = list(execute_msg(attempted))
        assert len(results) == 2
        assert results[0].metadata is not None
        assert results[0].metadata["tool_status"] == "denied"
        assert executed == ["python check_viewer.py"]
        # A later message reuses call index zero: it must not inherit the denial.
        later = calls("python another_check.py")
        later_results = list(execute_msg(later))
        episode = [
            Message("user", "Rehearse viewer"),
            attempted,
            *results,
            later,
            *later_results,
        ]
        notice = ran_vs_asked_notice(episode)
        assert notice is not None
        assert "python viewer.py" not in notice.content
        assert f"- {tool}: python check_viewer.py" in notice.content
        assert f"- {tool}: python another_check.py" in notice.content
        denied_only = calls("python viewer.py")
        assert ran_vs_asked_notice([denied_only, *execute_msg(denied_only)]) is None
        completion = (
            [Message("assistant", "Done.\n@complete(call-end): {}"), COMPLETE[1]]
            if native
            else COMPLETE
        )
        manager = _log(tmp_path, *episode, *completion)
        (saved_notice,) = _complete(manager)
        assert saved_notice.content == notice.content
    finally:
        set_tool_format("markdown")


def test_a_long_command_keeps_its_end():
    script = "cat > run.py <<EOF\n" + "x = 1\n" * 60 + "EOF\npython viewer.py"
    notice = ran_vs_asked_notice([Message("assistant", f"```shell\n{script}\n```")])
    assert notice is not None
    assert " … " in notice.content
    assert "python viewer.py" in notice.content


def test_no_notice_for_a_subagent(monkeypatch):
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "child")
    assert ran_vs_asked_notice([RUN]) is None


def test_subagent_complete_ends_on_the_first_call(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "child")
    manager = _log(tmp_path, RUN, COMPLETE[0])
    with pytest.raises(SessionCompleteException):
        _complete(manager)
    assert count_notices(manager.log.messages) == 0
