"""The guard that refuses ``sleep N; check`` polling in the shell."""

import pytest


@pytest.mark.parametrize(
    ("command", "check"),
    [
        ("sleep 30; gh pr checks 42", "gh pr checks 42"),
        ("sleep 1m && make test", "make test"),
        ("gh pr checks 1; sleep 30", "gh pr checks 1"),
        ("while ! curl -s localhost:5700; do sleep 5; done", "curl -s localhost:5700"),
        ("until grep -q done f.log; do sleep 10; done", "grep -q done f.log"),
        ("for i in 1 2 3; do sleep 10; tail -5 x.log; done", "tail -5 x.log"),
        # a poll after a here-document, whose text may hold a lone quote
        ("cat > n <<'EOF'\nit's\nEOF\nsleep 30; gh pr checks 1", "gh pr checks 1"),
        # not a here-document: `<<` is a shift
        ("echo $((1<<3))\nsleep 30\ngh pr checks 1", "gh pr checks 1"),
    ],
)
def test_find_sleep_poll_detects_chains(command: str, check: str):
    from gptme.tools.watch import _find_sleep_poll

    found = _find_sleep_poll(command)
    assert found is not None
    assert found[1] == check


@pytest.mark.parametrize(
    "command",
    [
        "sleep 30",  # bare delay: nothing to poll
        "sleep 2; ls",  # short settle delay
        "echo sleep 30; ls",  # sleep is an argument, not a command
        'git commit -m "sleep 30; fix"',
        # a script for another shell, passed as a here-document
        "ssh host 'bash -s' <<'EOF'\nset -e\nsleep 5\ntmux ls\nEOF",
        "ssh host bash <<-EOF\n\tsleep 5\n\ttmux ls\n\tEOF",
        "out=$(ssh host bash <<EOF\nsleep 5\ntmux ls\nEOF\n)",
        "pytest tests/",
    ],
)
def test_find_sleep_poll_allows_non_polls(command: str):
    from gptme.tools.watch import _find_sleep_poll

    assert _find_sleep_poll(command) is None


def test_sleep_poll_guard_hook_refuses_with_watch_suggestion():
    from gptme.hooks.confirm import ConfirmAction
    from gptme.tools.base import ToolUse
    from gptme.tools.watch import sleep_poll_guard_hook

    tool_use = ToolUse(tool="shell", args=[], content="sleep 30; gh pr checks 42")
    result = sleep_poll_guard_hook(tool_use)
    assert result is not None
    assert result.action == ConfirmAction.SKIP
    assert "until gh pr checks 42 --every 30s" in (result.message or "")


@pytest.mark.parametrize("tool_format", ["markdown", "xml", "tool"])
def test_sleep_poll_guard_hint_runs_in_the_active_format(monkeypatch, tool_format):
    """The model copies this hint, so it has to be a call that runs."""
    from gptme.tools import ToolFormat, tools_loaded_as, watch
    from gptme.tools.base import ToolUse

    monkeypatch.setattr(watch, "get_tool_format", lambda: tool_format)
    check = "gh pr checks 42"
    result = watch.sleep_poll_guard_hook(ToolUse("shell", [], f"sleep 30; {check}"))
    assert result is not None and result.message
    text_format: ToolFormat = "xml" if tool_format == "xml" else "markdown"
    with tools_loaded_as([watch.tool]):
        (call,) = ToolUse.iter_from_content(
            result.message, tool_format_override=text_format
        )
    assert call.tool == "watch"
    assert (call.content or "").strip() == f"until {check} --every 30s --timeout 30m"


def test_sleep_poll_guard_does_not_suggest_half_a_heredoc_command():
    """The check's here-document is not part of it, so `until` could not run it."""
    from gptme.tools.base import ToolUse
    from gptme.tools.watch import sleep_poll_guard_hook

    command = "sleep 30; ssh host bash <<EOF\ntest -f done\nEOF"
    result = sleep_poll_guard_hook(ToolUse("shell", [], command))
    assert result is not None
    assert result.message is not None
    assert "watch timer 30s" in result.message
    assert "until" not in result.message


@pytest.mark.parametrize(
    "command",
    [
        "sleep 30; grep -q done f.log 2>/dev/null",
        "sleep 30; curl -s localhost:5700 > /dev/null",
        "sleep 30; test -f done || ls | wc -l",
    ],
)
def test_sleep_poll_guard_hint_matches_what_until_accepts(command: str):
    """`until` refuses any unquoted operator; the hint must not suggest it then."""
    from gptme.tools.base import ToolUse
    from gptme.tools.watch import sleep_poll_guard_hook

    result = sleep_poll_guard_hook(ToolUse("shell", [], command))
    assert result is not None
    assert result.message is not None
    assert "watch timer 30s" in result.message
    assert "until" not in result.message


def test_sleep_poll_guard_keeps_the_until_hint_for_a_quoted_heredoc_word():
    """A quoted `<<` is an argument, so the check still runs under `until`."""
    from gptme.tools.base import ToolUse
    from gptme.tools.watch import sleep_poll_guard_hook

    result = sleep_poll_guard_hook(ToolUse("shell", [], 'sleep 30; grep -q "<<" log'))
    assert result is not None
    assert result.message is not None
    assert "until" in result.message


def test_sleep_poll_guard_hook_ignores_other_tools_and_plain_commands():
    from gptme.tools.base import ToolUse
    from gptme.tools.watch import sleep_poll_guard_hook

    watch = ToolUse(tool="watch", args=[], content="until ls --every 30s")
    assert sleep_poll_guard_hook(watch) is None
    assert sleep_poll_guard_hook(ToolUse(tool="shell", args=[], content="ls")) is None


def test_sleep_poll_guard_hook_lets_a_typed_command_run():
    """``/shell a; sleep 30; b`` is the user's own command, not a poll."""
    from gptme.tools.base import ToolUse
    from gptme.tools.watch import sleep_poll_guard_hook

    command = "touch a; sleep 30; touch b"
    assert sleep_poll_guard_hook(ToolUse("shell", [], command)) is not None
    typed = ToolUse("shell", [], command, _human_approved=True)
    assert sleep_poll_guard_hook(typed) is None
