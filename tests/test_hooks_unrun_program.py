"""Tests for the unrun_program hook (gptme/gptme#6491)."""

import json

import pytest

from gptme.hooks import HookType, clear_hooks, get_hooks, init_hooks
from gptme.hooks.unrun_program import _MAX_NOTICES, NOTICE, unrun_program_hook
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.base import get_tool_format, set_tool_format

REQUEST = "Can you do a dress rehearsal with viewer.py? Pause, save, reopen it."


@pytest.fixture(autouse=True)
def _tools():
    before = get_tool_format()
    init_tools(allowlist=["shell", "save", "read", "ipython"])
    yield
    set_tool_format(before)


def _step(command: str, output: str = "ok", thinking: str = "") -> list[Message]:
    """One markdown shell call and its result."""
    think = f"<think>\n{thinking}\n</think>\n" if thinking else ""
    return [
        Message("assistant", f"{think}Running it.\n\n```shell\n{command}\n```"),
        Message("system", f"Ran command: `{command}`\n\n```stdout\n{output}\n```"),
    ]


def _run(*messages: Message, request: str = REQUEST) -> list:
    return list(unrun_program_hook([Message("user", request), *messages]))


def test_notice_after_script_run():
    out = _run(*_step("ls"), *_step("python3 rehearse.py"))
    assert len(out) == 1
    assert out[0].role == "system" and out[0].hide
    assert out[0].content == NOTICE


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q",
        "cd app && python -u check.py",
        "python3 -c 'import viewer'",
        "python3 - <<'EOF'\nimport viewer\nEOF",
        "node check.mjs",
        "cargo test",
    ],
)
def test_script_and_test_commands_count(command):
    assert _run(*_step(command))


@pytest.mark.parametrize("command", ["ls", "cat viewer.py", "cat <<EOF\nhi\nEOF"])
def test_other_commands_do_not_count(command):
    assert not _run(*_step(command))


@pytest.mark.parametrize(
    "request_text",
    [
        "Fix the failing test in viewer.py",
        "Rotate the API key and open a new window",
        "Run the migration with --dry-run",
        "Make it work in non-interactive mode",
        "Fix the bug in interactive mode",
        "add an --interactive flag",
        "Make the plot interactive",
        "run through the test suite",
        "do a dry run of the migration",
        "make it non interactive",
        "Fix the TUI layout",
        "Add keypress handling to the parser",
    ],
)
def test_ordinary_requests_get_no_notice(request_text):
    assert not _run(*_step("pytest -q"), request=request_text)


@pytest.mark.parametrize(
    "request_text",
    [
        "Can you do a dress rehearsal with viewer.py?",
        "Run the app interactively and check that q quits",
        "Try it interactively",
        "Launch the TUI and press a few keys",
        "Walk through it in a real terminal",
        "Do a run-through of the app",
    ],
)
def test_requests_to_run_the_program_get_a_notice(request_text):
    assert _run(*_step("pytest -q"), request=request_text)


def test_many_flag_tokens_do_not_backtrack():
    """~44 flag tokens used to hang the regex for over 20 s."""
    import time

    from gptme.hooks.unrun_program import _TERMINAL_DRIVER

    start = time.monotonic()
    assert not _TERMINAL_DRIVER.search("tmux " + "-L x " * 44 + "-")
    assert _TERMINAL_DRIVER.search("tmux " + "-L x " * 44 + "new -d 'python x.py'")
    assert time.monotonic() - start < 2


def test_repeats_until_the_cap_and_resets_for_the_next_request():
    step = _step("python3 rehearse.py")
    assert _run(*step * _MAX_NOTICES)
    assert not _run(*step * (_MAX_NOTICES + 1))
    # A run followed by another step does not repeat the notice by itself.
    assert not _run(*step, *_step("ls"))
    # The same words again are a new request: no state is kept between calls.
    again = [Message("assistant", "Done."), Message("user", REQUEST)]
    assert _run(*step * (_MAX_NOTICES + 1), *again, *step)


def test_retried_generation_gets_the_same_notice():
    step = _step("python3 rehearse.py")
    assert _run(*step) == _run(*step) != []


@pytest.mark.parametrize(
    "command",
    [
        "tmux new-session -d 'python viewer.py'",
        "tmux -L rehearsal new-session -d 'python viewer.py'",
        "tmux send-keys -t s q Enter",
        "sudo tmux new-session -d 'python viewer.py'",
        "nohup tmux new -d 'python viewer.py'",
        "python3 -c 'import pty; pty.spawn(x)'",
    ],
)
def test_no_notice_once_a_terminal_was_used(command):
    assert not _run(*_step(command), *_step("pytest -q"))
    assert not _run(*_step(command))


def test_mentioning_tmux_does_not_count_as_using_it():
    """Reasoning about tmux, or a file that mentions it, is not a terminal run."""
    assert _run(*_step("python3 rehearse.py", thinking="Let me use tmux."))
    assert _run(*_step("cat README.md", output="use tmux"), *_step("pytest"))


@pytest.mark.parametrize(
    "command",
    [
        "which tmux",
        "tmux -V",
        "tmux list-sessions",
        "tmux kill-server",
        "command -v tmux || echo missing",
        "grep -rn pty .",
        "pip install pexpect",
        "echo 'import pexpect' > helper.py",
    ],
)
def test_probes_and_setup_do_not_count_as_terminal_use(command):
    """`which tmux` then an import-based script is exactly the #6491 failure."""
    assert _run(*_step(command), *_step("python3 rehearse.py"))


def test_saved_text_mentioning_a_driver_is_not_terminal_use():
    save = Message(
        "assistant",
        "Saving.\n\n```save rehearse.py\nimport pexpect  # tmux pty\n```",
    )
    assert _run(save, Message("system", "Saved"), *_step("python3 rehearse.py"))


@pytest.mark.parametrize(
    "result",
    [
        Message(
            "system", "Tool execution denied: no", metadata={"tool_status": "denied"}
        ),
        Message("system", "[policy-block] tmux is not allowed"),
        Message("system", "Ran command\n\n```stdout\nno server\n```\nReturn code: 1"),
    ],
)
def test_denied_or_failed_terminal_call_does_not_silence(result):
    call = _step("tmux new-session -d 'python viewer.py'")[0]
    assert _run(call, result, *_step("python3 rehearse.py"))


def test_harness_nudge_does_not_start_a_new_request():
    nudge = Message(
        "user", "<system>No tool call</system>", metadata={"harness_nudge": True}
    )
    assert _run(Message("assistant", "Hm."), nudge, *_step("pytest -q"))
    assert not _run(*_step("pytest -q") * _MAX_NOTICES, nudge, *_step("pytest -q"))


def test_only_right_after_a_tool_result():
    call = _step("pytest -q")[0]
    assert not _run()
    assert not _run(call)
    assert not list(unrun_program_hook([]))


def test_native_tool_calls():
    set_tool_format("tool")
    args = json.dumps({"command": "python3 rehearse.py"})
    call = Message("assistant", f"Running it.\n\n@shell(call_1): {args}")
    result = Message("system", "Ran command", call_id="call_1")
    assert _run(call, result)

    args = json.dumps({"command": "tmux new-session -d 'python viewer.py'"})
    tmux = Message("assistant", f"Starting it.\n\n@shell(call_0): {args}")
    tmux_result = Message("system", "Ran command", call_id="call_0")
    assert not _run(tmux, tmux_result, call, result)


def test_failed_test_in_the_same_step_does_not_hide_a_started_terminal():
    """Both calls in one reply: tmux started, the test failed (own results)."""
    set_tool_format("tool")
    tmux_args = json.dumps({"command": "tmux new-session -d 'python viewer.py'"})
    test_args = json.dumps({"command": "pytest -q"})
    call = Message(
        "assistant",
        f"Both.\n\n@shell(call_a): {tmux_args}\n\n@shell(call_b): {test_args}",
    )
    started = Message("system", "Ran command", call_id="call_a")
    failed = Message("system", "Ran command\n\nReturn code: 1", call_id="call_b")
    assert not _run(call, started, failed, *_step("pytest -q"))
    # The terminal call itself failing still leaves the notice on.
    assert _run(
        call, failed.__class__("system", "Return code: 1", call_id="call_a"), failed
    )


def test_terminal_run_through_ipython_counts():
    set_tool_format("markdown")
    spawn = [
        Message(
            "assistant",
            "Driving it.\n\n```ipython\nimport pexpect\nchild = pexpect.spawn('python viewer.py')\n```",
        ),
        Message("system", "Executed code"),
    ]
    assert not _run(*spawn, *_step("pytest -q"))


@pytest.mark.parametrize(
    "result",
    [
        (
            "Executed code block.\n\nException during execution on line 2:\n"
            "  FileNotFoundError: [Errno 2] No such file or directory: 'viewer.py'"
        ),
        "Executed code block (kernel).\n\nProcess exited with code 1\n",
    ],
)
def test_failed_ipython_terminal_cell_does_not_silence(result):
    set_tool_format("markdown")
    spawn = [
        Message(
            "assistant",
            "Driving it.\n\n```ipython\nimport pexpect\nchild = pexpect.spawn('python viewer.py')\n```",
        ),
        Message("system", result),
    ]
    assert _run(*spawn, *_step("pytest -q"))


def test_opt_in_only(monkeypatch):
    """Default-on for every user is Erik's call (gptme/gptme#6623): opt-in for now."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        "gptme.config.get_config",
        lambda: SimpleNamespace(get_env=lambda key, default=None: default),
    )
    clear_hooks()
    try:
        init_hooks(interactive=True, no_confirm=True)
        assert "unrun_program" not in [
            h.name for h in get_hooks(HookType.GENERATION_PRE)
        ]
        clear_hooks()
        init_hooks(allowlist=["unrun_program"])
        assert "unrun_program" in [h.name for h in get_hooks(HookType.GENERATION_PRE)]
    finally:
        clear_hooks()


@pytest.mark.parametrize(
    "batch",
    [
        "list-sessions; new-session python viewer.py",
        "list-sessions\nsend-keys s q Enter",
    ],
)
def test_later_launch_in_a_tmux_batch_counts(batch):
    """The tmux tool runs every operation of a batch, not only the first."""
    set_tool_format("tool")
    args = json.dumps({"command": batch})
    tmux = Message("assistant", f"Starting it.\n\n@tmux(call_0): {args}")
    result = Message("system", "Ran command", call_id="call_0")
    assert not _run(tmux, result, *_step("pytest -q"))
